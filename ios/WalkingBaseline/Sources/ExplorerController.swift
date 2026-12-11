import SwiftUI
import ARKit
import RealityKit
import CoreImage

/// Delegate queue and all UI/AR mutations run on main; inference runs on its own serial queue.
final class ExplorerController: NSObject, ObservableObject, ARSessionDelegate {
    let view = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
    @Published var status = "Loading offline room…"
    @Published var reading = "No Wi-Fi measurements imported"
    @Published var selected = "Tap a mapped surface to inspect Wi-Fi"
    @Published private(set) var currentDBM: Float?
    @Published private(set) var hasTapResult = false
    @Published var poseText = "Location not established"
    @Published var busy = false
    @Published var ready = false
    @Published var aligned = false
    @Published var sampleCount = 0
    @Published var network = "Not surveyed"
    private(set) var room: RoomModel?
    private(set) var survey: WiFiSurvey?
    private var mapFromSession: simd_float4x4?
    private var root: AnchorEntity?
    private var heatmapOverlay: Entity?
    @Published var showsHeatmap = UserDefaults.standard.object(forKey: "showsRoomHeatmap") as? Bool ?? true {
        didSet {
            heatmapOverlay?.isEnabled = showsHeatmap
            UserDefaults.standard.set(showsHeatmap, forKey: "showsRoomHeatmap")
        }
    }
    @Published var showingMap = false {
        didSet {
            guard showingMap != oldValue else { return }
            updatePresentation()
            rebuildOverlay(preserveSelection:true)
        }
    }
    private var detailedScan: DetailedScan?
    private var displayingDetail=false
    private var scanEntity: ModelEntity?
    private func updatePresentation() {
        view.environment.background = showingMap ? .color(.init(white:0.08,alpha:1)) : .cameraFeed()
        if showingMap {
            view.environment.sceneUnderstanding.options.remove(.occlusion)
        } else if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            view.environment.sceneUnderstanding.options.insert(.occlusion)
        }
    }
    private var renderedFloor: Float?
    private var floorTiles=Set<SIMD2<Int>>()
    private let tileSize: Float=0.2
    private var floorY: Float?
    @Published var heatRange = -90 ... -40
    private var sessionID = UUID()
    private var roomLoadID = UUID()
    @Published private(set) var trackingNormal = false
    private var lastDiagnostic: TimeInterval = -10
    private var lastUpdate: TimeInterval = 0
    private var lastAlignment: TimeInterval = 0
    private let worker = DispatchQueue(label: "offline.localizer", qos: .userInitiated)
    private var localizer: OfflineLocalizer? // only read/written on worker
    private let ciContext = CIContext()
    var supportsAR: Bool { ARWorldTrackingConfiguration.isSupported }

    @Published var rooms: [RoomChoice] = []
    @Published var roomName = "No room selected"
    override init() {
        super.init()
        rooms = RoomLibrary.choices()
        let saved = UserDefaults.standard.string(forKey: "selectedRoom")
        let newRoom = rooms.first { $0.folder.deletingLastPathComponent().lastPathComponent == "Additional" }
        let preferNew = newRoom != nil && UserDefaults.standard.string(forKey:"lastFeaturedRoom") != newRoom?.id
        if let first = (preferNew ? newRoom : nil) ?? rooms.first(where: {$0.id == saved}) ?? rooms.first {
            if preferNew { UserDefaults.standard.set(first.id,forKey:"lastFeaturedRoom") }
            selectRoom(first)
        }
        else { status = "Import an offline .wifiroom package in Survey tools." }
    }
    private var surveyURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("wifi-\(room?.mapID ?? "none").json")
    }
    func selectRoom(_ choice: RoomChoice) {
        invalidate(); scanEntity=nil; detailedScan=nil; displayingDetail=false; ready=false; room=nil; survey=nil; sampleCount=0; network="Not surveyed"
        roomName=choice.name; status="Loading offline room…"
        roomLoadID=UUID(); let epoch=roomLoadID
        worker.async { [weak self] in
            guard let self else {return}
            do {
                let model=try RoomModel.load(from:choice.folder)
                let detailFolder=choice.folder.appendingPathComponent("DetailedScan")
                let detail=FileManager.default.fileExists(atPath:detailFolder.path) ? try DetailedScan(folder:detailFolder) : nil
                self.localizer=nil
                self.localizer=try OfflineLocalizer(database:choice.folder.appendingPathComponent("features.json").path)
                DispatchQueue.main.async {
                    guard self.roomLoadID==epoch else {return}
                    self.detailedScan=detail
                    self.room=model
                    let heights = model.vertices.map { $0[1] }.sorted()
                    self.floorY = heights[heights.count / 10]
                    self.survey=WiFiSurvey(mapID:model.mapID,network:"Not surveyed",radius:1.5,samples:[])
                    let surveyFile = FileManager.default.fileExists(atPath:self.surveyURL.path) ? self.surveyURL : choice.folder.appendingPathComponent("survey.json")
                    if let data=try? Data(contentsOf:surveyFile),
                       let saved=try? JSONDecoder().decode(WiFiSurvey.self,from:data).validated(for:model.mapID) {self.survey=saved}
                    self.ready=true;self.updateSurveyLabels()
                    UserDefaults.standard.set(model.mapID,forKey:"selectedRoom")
                    self.status=self.supportsAR ? "Room ready. Move slowly, then Locate me." : "Simulator: UI only. Use a physical iPhone to locate and walk."
                }
            } catch {DispatchQueue.main.async {if self.roomLoadID==epoch {self.status=error.localizedDescription}}}
        }
    }
    func importRoom(_ url: URL) {
        guard !busy else {return};busy=true
        worker.async { [weak self] in
            guard let self else {return}
            do {
                let folder=try RoomLibrary.importPackage(url)
                let choices=RoomLibrary.choices()
                DispatchQueue.main.async {
                    self.busy=false;self.rooms=choices
                    if let choice=choices.first(where:{$0.folder.path==folder.path}) ?? choices.last {self.selectRoom(choice)}
                }
            } catch {DispatchQueue.main.async {self.busy=false;self.status=error.localizedDescription}}
        }
    }
    func start() {
        guard ARWorldTrackingConfiguration.isSupported else {
            status = "Simulator: UI only. Camera localization and walking require a physical iPhone."
            return
        }
        updatePresentation()
        view.session.delegate = self
        view.session.delegateQueue = .main
        let gesture = UITapGestureRecognizer(target: self, action: #selector(tapped(_:)))
        view.addGestureRecognizer(gesture)
        reset()
    }
    func reset() {
        invalidate()
        guard ARWorldTrackingConfiguration.isSupported else { return }
        let configuration = ARWorldTrackingConfiguration()
        configuration.worldAlignment = .gravity
        configuration.planeDetection = [.horizontal, .vertical]
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            configuration.sceneReconstruction = .mesh
            updatePresentation()
        }
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            configuration.frameSemantics.insert(.sceneDepth)
        }
        view.session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
        status = "Move slowly until tracking is normal, then Locate me."
    }
    private func invalidate() {
        showingMap=false
        sessionID = UUID(); mapFromSession = nil; aligned = false; trackingNormal = false
        root?.removeFromParent(); root = nil; renderedFloor = nil
        heatmapOverlay = nil
        currentDBM=nil; hasTapResult=false
        poseText = "Location not established"; reading = "Locate first to read Wi-Fi"
        selected = "Tap a mapped surface after localization"
    }
    func suspend() { invalidate(); view.session.pause() }
    func locate() {
        guard ready, !busy, trackingNormal, let frame=view.session.currentFrame else {
            status = "Wait for normal tracking on a physical iPhone."; return
        }
        // Preserve capture-time camera pose, intrinsics, and unrotated sensor pixels together.
        let epoch=sessionID, capturedPose=frame.camera.transform, capturedTime=frame.timestamp
        let k=frame.camera.intrinsics, buffer=frame.capturedImage
        let width=CVPixelBufferGetWidth(buffer), height=CVPixelBufferGetHeight(buffer)
        let scale=min(1.0, 1280.0/Double(max(width,height)))
        let outputWidth=Int(Double(width)*scale), outputHeight=Int(Double(height)*scale)
        let sx=Double(outputWidth)/Double(width), sy=Double(outputHeight)/Double(height)
        let intrinsics: [NSNumber] = [NSNumber(value: Double(k[0].x)*sx),0,NSNumber(value: Double(k[2].x)*sx),
                                    0,NSNumber(value: Double(k[1].y)*sy),NSNumber(value: Double(k[2].y)*sy),0,0,1]
        busy=true; status="Locating on this iPhone…"
        worker.async { [weak self] in
            guard let self else { return }
            let image=CIImage(cvPixelBuffer: buffer).transformed(by: CGAffineTransform(scaleX: sx, y: sy))
            let result: [AnyHashable: Any]
            if let jpeg=self.ciContext.jpegRepresentation(of: image, colorSpace: CGColorSpaceCreateDeviceRGB(), options: [:]),
               let localizer=self.localizer {
                // ARKit camera +Y points up. Project world up onto the sensor axes.
                let rightY = capturedPose.columns.0.y
                let upY = capturedPose.columns.1.y
                let turns = abs(rightY) > abs(upY) ? (rightY < 0 ? 1 : 3) : (upY < 0 ? 2 : 0)
                result=localizer.localizeJPEG(jpeg, intrinsics: intrinsics, quarterTurns: turns)
            } else { result=["success": false, "reason": "Could not capture camera image."] }
            DispatchQueue.main.async {
                self.busy=false
                guard self.sessionID==epoch, self.trackingNormal,
                      let current=self.view.session.currentFrame, current.timestamp-capturedTime<120 else {
                    self.status="Tracking/session changed during localization. Please locate again."; return
                }
                guard result["success"] as? Bool == true, let rows=result["pose"] as? [NSNumber],
                      let mapFromCV=simd_float4x4.fromRows(rows) else {
                    self.status=result["reason"] as? String ?? "Pose rejected. Try another view."
                    return
                }
                let mapFromCamera=Alignment.arCameraPose(fromCV: mapFromCV)
                self.mapFromSession=Alignment.mapFromSession(mapFromCamera: mapFromCamera, sessionFromCamera: capturedPose)
                self.aligned=true; self.lastAlignment=current.timestamp
                self.rebuildOverlay()
                let photoSignal=self.survey?.estimate(at: mapFromCamera.position)
                self.hasTapResult=false
                self.selected="Photo location: " + self.describe(photoSignal)
                self.status="Located offline (\(result["inliers"] ?? 0) inliers). Walk and turn; tap a surface."
            }
        }
    }
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        #if DEBUG
        if frame.timestamp - lastDiagnostic > 5 {
            lastDiagnostic = frame.timestamp
            let buffer = frame.capturedImage
            if CVPixelBufferGetPlaneCount(buffer) > 0 && CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess {
                defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
                if let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) {
                    let pixels = base.assumingMemoryBound(to: UInt8.self)
                    let width = CVPixelBufferGetWidthOfPlane(buffer, 0)
                    let height = CVPixelBufferGetHeightOfPlane(buffer, 0)
                    let row = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
                    let levels = (1...8).flatMap { y in (1...8).map { x in pixels[(height*y/9)*row + width*x/9] } }
                    NSLog("Room camera: %dx%d luma %d..%d tracking %@ view %@", width, height, Int(levels.min() ?? 0), Int(levels.max() ?? 0), String(describing: frame.camera.trackingState), String(describing: view.bounds))
                }
            }
        }
        #endif
        let normal: Bool
        if case .normal=frame.camera.trackingState {normal=true} else {normal=false}
        if trackingNormal && !normal {invalidate();status="Tracking lost. Locate again when tracking is normal."}
        if trackingNormal != normal { trackingNormal=normal }
        root?.isEnabled=trackingNormal
        if !normal {
            let hint: String
            switch frame.camera.trackingState {
            case .limited(.initializing): hint = "Starting tracking. Slowly move the phone sideways while looking at furniture."
            case .limited(.insufficientFeatures): hint = "Too little detail. Uncover the rear camera and aim at well-lit furniture."
            case .limited(.excessiveMotion): hint = "Move more slowly and hold the phone steady."
            case .limited(.relocalizing): hint = "Return to your previous view or tap Reset."
            default: hint = "Camera tracking unavailable. Check camera access, then tap Reset."
            }
            if status != hint { status = hint }
            if reading != "Waiting for camera tracking" { reading="Waiting for camera tracking"; selected="" }
            return
        }
        guard frame.timestamp-lastUpdate>0.2 else { return }; lastUpdate=frame.timestamp
        guard let mapFromSession else {
            if ready && !busy && reading == "Waiting for camera tracking" { status="Offline room ready. Tap Locate me."; reading="Ready to locate" }; return
        }
        if !showingMap, sampleCount > 0, let floor = detectedFloor(frame), renderedFloor.map({ abs(floor - $0) > 0.04 }) ?? true {
            rebuildOverlay()
        }
        let pose=mapFromSession*frame.camera.transform, p=pose.position
        let forward = -SIMD3(pose.columns.2.x, pose.columns.2.y, pose.columns.2.z)
        let yaw=atan2(forward.x,-forward.z)*180 / .pi
        poseText=String(format:"x %.2f  y %.2f  z %.2f m · yaw %.0f°",p.x,p.y,p.z,yaw)
        let estimate=survey?.estimate(at:p)
        currentDBM=estimate
        reading="Here: " + describe(estimate)
        if frame.timestamp-lastAlignment>60 && !busy { status="AR tracking can drift. Tap Locate me to refresh alignment." }
    }
    func sessionWasInterrupted(_ session: ARSession) { invalidate(); status="Session interrupted. Locate again after returning." }
    func sessionInterruptionEnded(_ session: ARSession) { reset() }
    func session(_ session: ARSession, didFailWithError error: Error) { invalidate(); status=error.localizedDescription }
    private func describe(_ signal: Float?) -> String {
        signal.map { String(format:"≈ %.0f dBm (survey estimate)", $0) } ?? "No measured coverage"
    }
    @objc private func tapped(_ recognizer: UITapGestureRecognizer) {
        guard trackingNormal, let transform=mapFromSession, let room, let root else { return }
        root.children.filter { $0.name == "selection" }.forEach { $0.removeFromParent() }
        let location = recognizer.location(in:view)
        guard let ray=view.ray(through:location), let frame=view.session.currentFrame else { return }
        let origin=(transform*SIMD4(ray.origin,1)).xyz
        let direction=simd_normalize((transform*SIMD4(ray.direction,0)).xyz)
        var worldPoint: SIMD3<Float>?
        hasTapResult=true
        var target: SIMD3<Float>?
        if showingMap {
            target = displayingDetail ? detailedScan?.hit(origin:origin,direction:direction) : room.scanHit(origin:origin,direction:direction)
            if let floorY, direction.y < -0.001 {
                let t=(floorY+0.012-origin.y)/direction.y
                let p=origin+t*direction
                if t>0, t<30, t < (target.map { simd_distance(origin,$0) } ?? .infinity),
                   floorTiles.contains(SIMD2(Int(floorf(p.x/tileSize)),Int(floorf(p.z/tileSize)))) {
                    target=p
                }
            }
        } else {
            let plane=view.raycast(from:location,allowing:.existingPlaneGeometry,alignment:.any).first
            worldPoint = depthHit(location, frame:frame, origin:ray.origin, direction:ray.direction)
                ?? plane?.worldTransform.position
            target = worldPoint.map { (transform*SIMD4($0,1)).xyz }
                ?? (room.triangles.isEmpty ? nil : room.hit(origin:origin,direction:direction))
        }
        // The surveyed floor may extend beyond ARKit's detected plane polygon.
        // Intersect the floor at its world depth and check the tile footprint even when colors are hidden.
        if !showingMap, target == nil, let floor=renderedFloor, let floorY, ray.direction.y < -0.01 {
            let distance=(floor+0.012-ray.origin.y)/ray.direction.y
            if distance>0, distance<30 {
                let world=ray.origin+distance*ray.direction
                let p=(transform*SIMD4(world,1)).xyz
                // Invert the same vertical projection used to draw the tiles.
                let upInMap=transform.columns.1.xyz
                if abs(upInMap.y)>0.1 {
                    let source=p+upInMap*((floorY-p.y)/upInMap.y)
                    let cell=SIMD2(Int(floorf(source.x/tileSize)),Int(floorf(source.z/tileSize)))
                    if floorTiles.contains(cell) { target=p; worldPoint=world }
                }
            }
        }
        guard let p=target else {
            if showingMap { selected="No scanned surface at this point"; return }
            selected="Surface depth unavailable. Pan across the target, then tap again."
            return
        }
        let distance=simd_distance(p,origin)
        var query=p
        if let worldPoint, let floor=renderedFloor, let floorY, abs(worldPoint.y-floor)<0.10 {
            let upInMap=transform.columns.1.xyz
            if abs(upInMap.y)>0.1 {query += upInMap*((floorY-query.y)/upInMap.y)}
        }
        selected=String(format:"Tapped %.1f m away · ",distance)+describe(survey?.estimate(at:query))
        let dot=ModelEntity(mesh:.generateSphere(radius:min(0.025, max(0.003,distance*0.004))),
                            materials:[UnlitMaterial(color:.white)])
        dot.name="selection"; dot.position=p; root.addChild(dot)
    }

    private func depthHit(_ point: CGPoint, frame: ARFrame, origin: SIMD3<Float>,
                          direction: SIMD3<Float>) -> SIMD3<Float>? {
        guard let depth=frame.sceneDepth, let orientation=view.window?.windowScene?.interfaceOrientation,
              view.bounds.width>0, view.bounds.height>0 else { return nil }
        let uv=CGPoint(x:point.x/view.bounds.width,y:point.y/view.bounds.height)
            .applying(frame.displayTransform(for:orientation,viewportSize:view.bounds.size).inverted())
        guard (0..<1).contains(uv.x), (0..<1).contains(uv.y) else { return nil }
        let buffer=depth.depthMap
        let x=Int(uv.x*CGFloat(CVPixelBufferGetWidth(buffer))), y=Int(uv.y*CGFloat(CVPixelBufferGetHeight(buffer)))
        if let confidence=depth.confidenceMap {
            guard CVPixelBufferLockBaseAddress(confidence,.readOnly)==kCVReturnSuccess else {return nil}
            defer { CVPixelBufferUnlockBaseAddress(confidence,.readOnly) }
            guard let base=CVPixelBufferGetBaseAddress(confidence),
                  base.load(fromByteOffset:y*CVPixelBufferGetBytesPerRow(confidence)+x,as:UInt8.self)>0 else {return nil}
        }
        guard CVPixelBufferLockBaseAddress(buffer,.readOnly)==kCVReturnSuccess else {return nil}
        defer { CVPixelBufferUnlockBaseAddress(buffer,.readOnly) }
        guard let base=CVPixelBufferGetBaseAddress(buffer) else {return nil}
        let z=base.load(fromByteOffset:y*CVPixelBufferGetBytesPerRow(buffer)+4*x,as:Float.self)
        let forward = -frame.camera.transform.columns.2.xyz
        let cosine=simd_dot(forward,direction)
        guard z.isFinite, z>0.1, z<5, cosine>0.1 else { return nil }
        return origin+direction*(z/cosine)
    }
    func importSurvey(_ url: URL) {
        let access=url.startAccessingSecurityScopedResource(); defer { if access {url.stopAccessingSecurityScopedResource()} }
        do {
            guard let room else {throw RoomError.invalidRoom}
            let size=try url.resourceValues(forKeys:[.fileSizeKey]).fileSize ?? 0
            guard size<2_000_000 else {throw RoomError.invalidSurvey}
            let next=try JSONDecoder().decode(WiFiSurvey.self,from:Data(contentsOf:url)).validated(for:room.mapID)
            try JSONEncoder().encode(next).write(to:surveyURL,options:.atomic)
            survey=next; updateSurveyLabels(); rebuildOverlay(); status="Survey imported for \(next.network)."
        } catch {status=error.localizedDescription}
    }
    func addMeasurement(dbm: Float, network: String) {
        guard trackingNormal, let transform=mapFromSession, let frame=view.session.currentFrame, var s=survey else {status="Locate first with normal tracking.";return}
        guard dbm.isFinite, (-120 ... -10).contains(dbm), !network.trimmingCharacters(in:.whitespaces).isEmpty else {status="Enter a network name and a dBm reading from −120 to −10.";return}
        guard s.samples.isEmpty || s.network==network else {status="Import an empty survey before changing networks; readings must not be mixed.";return}
        guard s.samples.count<5000 else {status="Survey limit reached.";return}
        let p=(transform*frame.camera.transform).position
        s.network=network; s.samples.append(WiFiSample(position:[p.x,p.y,p.z],dbm:dbm,measuredAt:ISO8601DateFormatter().string(from:Date())))
        do {try JSONEncoder().encode(s).write(to:surveyURL,options:.atomic);survey=s;updateSurveyLabels();rebuildOverlay();status="External measurement recorded at current phone position."}
        catch {status=error.localizedDescription}
    }
    func exportSurvey() -> URL? {
        guard let survey else { return nil }
        do {try JSONEncoder().encode(survey).write(to:surveyURL,options:.atomic);return surveyURL}
        catch {status=error.localizedDescription;return nil}
    }
    private func updateSurveyLabels() {
        sampleCount=survey?.samples.count ?? 0
        network=survey?.network ?? "Not surveyed"
        let levels=survey?.samples.map(\.dbm) ?? []
        let low=Int(floor((levels.min() ?? -90)/5))*5
        heatRange=low ... max(low+5,Int(ceil((levels.max() ?? -40)/5))*5)
    }

    private func detectedFloor(_ frame: ARFrame) -> Float? {
        let planes=frame.anchors.compactMap { $0 as? ARPlaneAnchor }.filter { $0.alignment == .horizontal }
        func height(_ plane: ARPlaneAnchor) -> Float {
            (plane.transform*SIMD4(plane.center,1)).y
        }
        if let floor=planes.filter({ $0.classification == .floor }).min(by:{height($0)<height($1)}) {
            return height(floor)
        }
        // Unclassified horizontal planes are common on phones without LiDAR.
        return planes.filter { plane in
            guard case .none = plane.classification else { return false }
            let extent = plane.planeExtent
            return height(plane) < frame.camera.transform.position.y - 0.4 &&
                extent.width * extent.height > 1
        }.map(height).min()
    }

    private func makeScanEntity(_ room: RoomModel) -> ModelEntity? {
        if #available(iOS 18.0,*), let detailedScan {
            do {
                let entity=try MainActor.assumeIsolated { try detailedScan.entity() }
                displayingDetail=true
                return entity
            } catch {
                status="Detailed scan could not be displayed: "+error.localizedDescription
            }
        }
        var mesh=MeshDescriptor(name:"Room scan")
        if room.triangles.isEmpty {
            // A single indexed mesh renders the recorded lidar locations as small voxels.
            var vertices=[SIMD3<Float>](), indices=[UInt32]()
            let corners: [SIMD3<Float>] = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                                           [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]]
            let faces: [UInt32] = [0,2,1,0,3,2,4,5,6,4,6,7,0,1,5,0,5,4,
                                   3,7,6,3,6,2,0,4,7,0,7,3,1,2,6,1,6,5]
            for index in room.scanIndices {
                let v=room.vertices[index], center=SIMD3(v[0],v[1],v[2])
                let offset=UInt32(vertices.count)
                vertices.append(contentsOf:corners.map { center+$0*RoomModel.voxelRadius })
                indices.append(contentsOf:faces.map { offset+$0 })
            }
            mesh.positions=MeshBuffers.Positions(vertices)
            mesh.primitives = .triangles(indices)
        } else {
            mesh.positions=MeshBuffers.Positions(room.points)
            mesh.primitives = .triangles(room.triangles.flatMap { $0.map(UInt32.init) })
        }
        guard let resource=try? MeshResource.generate(from:[mesh]) else { return nil }
        var material=SimpleMaterial(color:.lightGray,roughness:0.9,isMetallic:false)
        if #available(iOS 18.0, *) {material.faceCulling = .none}
        return ModelEntity(mesh:resource,materials:[material])
    }

    private func rebuildOverlay(preserveSelection: Bool = false) {
        let marker = preserveSelection ? root?.findEntity(named:"selection") : nil
        root?.removeFromParent()
        heatmapOverlay = nil
        renderedFloor=nil
        floorTiles.removeAll(keepingCapacity:true)
        guard let transform=mapFromSession, let room, let survey else {return}
        let sessionFromMap=simd_inverse(transform)
        let anchor=AnchorEntity(world:sessionFromMap)
        view.scene.addAnchor(anchor);root=anchor;anchor.isEnabled=trackingNormal
        if let marker { anchor.addChild(marker) }
        if showingMap {
            if scanEntity == nil { scanEntity = makeScanEntity(room) }
            if let scanEntity { anchor.addChild(scanEntity) }
        }
        guard !survey.samples.isEmpty, let floorY else {return}
        let floor=view.session.currentFrame.flatMap(detectedFloor)
        guard showingMap || floor != nil else {return}
        renderedFloor=showingMap ? nil : floor
        // Keep the color meshes separate from the scan, selection marker, and tile footprint used for taps.
        let overlay = Entity()
        overlay.isEnabled = showsHeatmap
        anchor.addChild(overlay)
        heatmapOverlay = overlay
        let cell=tileSize
        var footprint=Set<SIMD2<Int>>()
        for v in room.vertices where abs(v[1]-floorY)<0.15 {
            footprint.insert(SIMD2(Int(floorf(v[0]/cell)),Int(floorf(v[2]/cell))))
        }
        var positions=Array(repeating:[SIMD3<Float>](),count:24)
        for tile in footprint {
            let x=Float(tile.x)*cell, z=Float(tile.y)*cell
            guard let dbm=survey.estimate(at:SIMD3(x+cell/2,floorY,z+cell/2)) else {continue}
            floorTiles.insert(tile)
            let fraction=(dbm-Float(heatRange.lowerBound))/Float(heatRange.upperBound-heatRange.lowerBound)
            let bin=min(23,max(0,Int(fraction*24)))
            for corner in [SIMD2(x,z),SIMD2(x,z+cell),SIMD2(x+cell,z+cell),SIMD2(x+cell,z)] {
                if showingMap { positions[bin].append(SIMD3(corner.x,floorY+0.012,corner.y)); continue }
                var world=sessionFromMap*SIMD4(corner.x,floorY,corner.y,1)
                world.y=(floor ?? world.y)+0.012
                positions[bin].append((transform*world).xyz)
            }
        }
        for (bin,verts) in positions.enumerated() where !verts.isEmpty {
            var descriptor=MeshDescriptor(name:"Floor heat")
            descriptor.positions=MeshBuffers.Positions(verts)
            var indices=[UInt32]()
            for i in stride(from:0,to:verts.count,by:4) {
                indices += [0,1,2,0,2,3].map { UInt32(i+$0) }
            }
            descriptor.primitives = .triangles(indices)
            if let mesh=try? MeshResource.generate(from:[descriptor]) {
                var material=UnlitMaterial(color:UIColor(hue:CGFloat(bin)/69,saturation:0.95,brightness:1,alpha:1))
                material.blending = .transparent(opacity:.init(floatLiteral:0.40))
                if #available(iOS 18.0, *) { material.faceCulling = .none }
                overlay.addChild(ModelEntity(mesh:mesh,materials:[material]))
            }
        }
    }
}
private extension SIMD4 where Scalar==Float {var xyz: SIMD3<Float> {SIMD3(x,y,z)}}

// Spatially grouped, map-frame triangles. Rendering and tapping read the same surface data.
private struct DetailedScan {
    struct Block: Decodable {
        let first: Int
        let count: Int
        let low: SIMD3<Float>
        let high: SIMD3<Float>

        func entry(origin: SIMD3<Float>, direction: SIMD3<Float>) -> Float? {
            var near: Float = 0, far: Float = 30
            for axis in 0..<3 {
                if abs(direction[axis])<1e-7 {
                    if origin[axis]<low[axis] || origin[axis]>high[axis] { return nil }
                } else {
                    let a=(low[axis]-origin[axis])/direction[axis]
                    let b=(high[axis]-origin[axis])/direction[axis]
                    near=max(near,min(a,b)); far=min(far,max(a,b))
                }
            }
            return near<=far ? near : nil
        }
    }

    let folder: URL
    let vertices: Data
    let blocks: [Block]

    init(folder: URL) throws {
        self.folder=folder
        blocks=try JSONDecoder().decode([Block].self,from:Data(contentsOf:folder.appendingPathComponent("blocks.json")))
        vertices=try Data(contentsOf:folder.appendingPathComponent("surfaces.bin"),options:.mappedIfSafe)
        var first=0
        for block in blocks {
            guard block.first==first, block.count>0, block.count%3==0,
                  block.count<=vertices.count/20-first else {throw RoomError.invalidRoom}
            first+=block.count
        }
        guard first>0, first*20==vertices.count else {throw RoomError.invalidRoom}
    }

    @available(iOS 18.0, *)
    @MainActor func entity() throws -> ModelEntity {
        let count=vertices.count/20
        let mesh=try LowLevelMesh(descriptor:.init(vertexCapacity:count,vertexAttributes:[
            .init(semantic:.position,format:.float3,offset:0),
            .init(semantic:.uv0,format:.float2,offset:12)
        ],vertexLayouts:[.init(bufferIndex:0,bufferStride:20)],indexCapacity:count))
        mesh.withUnsafeMutableBytes(bufferIndex:0) { buffer in
            vertices.withUnsafeBytes { buffer.copyMemory(from:$0) }
        }
        mesh.withUnsafeMutableIndices { buffer in
            let indices=buffer.bindMemory(to:UInt32.self)
            for i in 0..<count {indices[i]=UInt32(i)}
        }
        // Batch adjacent spatial blocks to limit draw calls while retaining view culling.
        var parts=[LowLevelMesh.Part]()
        for start in stride(from:0,to:blocks.count,by:24) {
            let group=blocks[start..<min(start+24,blocks.count)]
            let first=group.first!, last=group.last!
            var low=first.low, high=first.high
            for block in group {low=simd_min(low,block.low);high=simd_max(high,block.high)}
            parts.append(.init(indexOffset:first.first*4,indexCount:last.first+last.count-first.first,
                               bounds:BoundingBox(min:low,max:high)))
        }
        mesh.parts.replaceAll(parts)
        let texture=try TextureResource.load(contentsOf:folder.appendingPathComponent("colors.png"),
                                              withName:nil,options:.init(semantic:.color))
        var material=UnlitMaterial()
        material.color = .init(tint:.white,texture:.init(texture))
        material.faceCulling = .none
        return try ModelEntity(mesh:MeshResource(from:mesh),materials:[material])
    }

    func hit(origin: SIMD3<Float>, direction: SIMD3<Float>) -> SIMD3<Float>? {
        let candidates=blocks.compactMap { block in
            block.entry(origin:origin,direction:direction).map { ($0,block) }
        }.sorted { $0.0<$1.0 }
        var nearest: Float=30
        vertices.withUnsafeBytes { raw in
            let floats=raw.bindMemory(to:Float.self)
            func vertex(_ i:Int) -> SIMD3<Float> { SIMD3(floats[i],floats[i+1],floats[i+2]) }
            for (entry,block) in candidates {
                if entry>=nearest {break}
                for i in stride(from:block.first*5,to:(block.first+block.count)*5,by:15) {
                    let a=vertex(i), e1=vertex(i+5)-a, e2=vertex(i+10)-a
                    let h=simd_cross(direction,e2), det=simd_dot(e1,h)
                    if abs(det)<1e-9 {continue}
                    let s=origin-a,u=simd_dot(s,h)/det
                    if u<0 || u>1 {continue}
                    let q=simd_cross(s,e1),v=simd_dot(direction,q)/det
                    if v<0 || u+v>1 {continue}
                    let t=simd_dot(e2,q)/det
                    if t>0.05 && t<nearest {nearest=t}
                }
            }
        }
        return nearest<30 ? origin+nearest*direction : nil
    }
}
