import SwiftUI
import RealityKit
import UniformTypeIdentifiers

@main
struct WalkingApp: App {
    var body: some SwiftUI.Scene { WindowGroup { ExplorerView() } }
}
struct ExplorerView: View {
    @StateObject private var controller=ExplorerController()
    @Environment(\.scenePhase) private var scenePhase
    @AppStorage("compactExplorerHUD") private var compact=false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var showingTools=false
    @State private var importing=false
    @State private var dbm=""
    @State private var network=""
    @State private var exportURL: URL?
    var body: some View {
        CameraView(controller:controller)
            .ignoresSafeArea()
            .overlay(alignment:.top) {
                VStack(alignment:.leading,spacing:6) {
                    if compact {
                        compactPanel
                    } else {
                        HStack {
                            VStack(alignment:.leading,spacing:2) {
                                Text(controller.roomName).font(.headline)
                                Label("Offline",systemImage:"checkmark.circle").font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                            toolsButton
                        }
                        .padding(.horizontal,12)
                        .background(.regularMaterial,in:RoundedRectangle(cornerRadius:16))
                    }
                    HStack(spacing:8) {
                        viewPicker
                        heatmapButton
                        if compact { locateButton }
                    }
                }
                .frame(maxWidth:500)
                .padding(.horizontal,12)
                .padding(.top,6)
            }
            .overlay(alignment:.bottom) {
                if !compact { detailsPanel.padding(.horizontal,12).padding(.bottom,6) }
            }
        .onChange(of:scenePhase) {phase in
            if phase == .active {controller.reset()} else if phase == .background {controller.suspend()}
        }
        .sheet(isPresented:$showingTools) {
            NavigationStack {
                Form {
                    Section("Offline room library") {
                        ForEach(controller.rooms) {room in
                            Button(room.name) {controller.selectRoom(room)}.disabled(controller.busy)
                        }
                        Button("Import room package (.wifiroom)") {importing=true}
                        Text("Prepare each scan once on a computer, then import its package. Localization and walking work offline on this phone.")
                    }
                    Section("Measured Wi-Fi survey") {
                        Toggle("Show Wi-Fi heatmap", isOn:$controller.showsHeatmap)
                        Text("Import a survey registered to this room’s GLB coordinates, in meters. Values shown are estimates from those measurements, not live iPhone RSSI.")
                        Button("Import survey JSON") {importing=true}
                        Button("Prepare survey export") {exportURL=controller.exportSurvey()}
                        if let exportURL {ShareLink("Share survey JSON",item:exportURL)}
                    }
                    Section("Record an external measurement here") {
                        Text("Locate first. Enter the signal strength measured by your Wi-Fi survey equipment at the current phone position.")
                        TextField("Network / BSSID and band",text:$network)
                        TextField("RSSI in dBm (for example −60)",text:$dbm).keyboardType(.numbersAndPunctuation)
                        Button("Save reading at my location") {
                            if let value=Float(dbm) {controller.addMeasurement(dbm:value,network:network)}
                        }.disabled(!controller.aligned || Float(dbm)==nil)
                    }
                    Section("Status") {Text(controller.status)}
                    Section("About") {
                        Text("All photo localization and AR rendering run on this iPhone. This build uses the project’s RootSIFT/PnP baseline. It does not run the desktop MeshLoc neural pipeline.")
                        Text("OpenCV is distributed under Apache 2.0. See the bundled OpenCV license.")
                    }
                }.navigationTitle("Survey tools").toolbar {Button("Done"){showingTools=false}}
            }
        }
        .fileImporter(isPresented:$importing,allowedContentTypes:[.json, .data]) {result in
            if case let .success(url)=result {
                if url.pathExtension.lowercased()=="wifiroom" {controller.importRoom(url)}
                else {controller.importSurvey(url)}
            }
        }
    }

    private var toolsButton: some View {
        Button { showingTools=true } label: {
            Image(systemName:"slider.horizontal.3").frame(width:44,height:44)
        }
        .accessibilityLabel("Survey tools")
    }

    private var viewPicker: some View {
        Picker("View",selection:$controller.showingMap) {
            Text("Camera").tag(false)
            Text("3D Map").tag(true)
        }
        .pickerStyle(.segmented)
        .frame(maxWidth:190)
        .background(.regularMaterial,in:RoundedRectangle(cornerRadius:9))
        .disabled(!controller.aligned)
        .accessibilityHint("Locate in the room to enable the 3D map.")
    }

    private var heatmapButton: some View {
        Button {
            controller.showsHeatmap.toggle()
        } label: {
            Image(systemName:controller.showsHeatmap ? "square.grid.3x3.fill" : "square.grid.3x3")
                .foregroundStyle(controller.showsHeatmap ? Color.accentColor : Color.secondary)
                .frame(width:44,height:44)
                .background(.regularMaterial,in:RoundedRectangle(cornerRadius:9))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(controller.showsHeatmap ? "Hide Wi-Fi heatmap" : "Show Wi-Fi heatmap")
        .accessibilityIdentifier("heatmapToggle")
    }

    private var locateButton: some View {
        Button(action:controller.locate) {
            HStack(spacing:5) {
                if controller.busy { ProgressView().tint(.white) }
                else { Image(systemName:"location.fill") }
                Text(controller.busy ? "Locating…" : controller.aligned ? "Relocate" : "Locate me")
            }
        }
        .buttonStyle(.borderedProminent)
        .disabled(!controller.ready || controller.busy || !controller.supportsAR || !controller.trackingNormal)
    }

    private var detailsToggle: some View {
        Button {
            withAnimation(reduceMotion ? nil : .easeInOut(duration:0.18)) { compact.toggle() }
        } label: {
            Label(compact ? "Show details" : "Hide details",
                  systemImage:compact ? "chevron.down" : "chevron.up")
                .font(.subheadline.weight(.semibold))
                .frame(minHeight:44)
        }
        .accessibilityIdentifier("detailsToggle")
    }

    private var compactPanel: some View {
        VStack(alignment:.leading,spacing:3) {
            HStack(spacing:8) {
                Label {
                    if let dbm=controller.currentDBM, controller.aligned {
                        Text(String(format:"≈ %.0f dBm",dbm))
                    } else {
                        Text(controller.aligned ? "No coverage" : "Unlocated")
                    }
                } icon: { Image(systemName:"wifi") }
                .font(.headline.monospacedDigit())
                .accessibilityLabel(controller.reading)
                Spacer(minLength:0)
                detailsToggle
                toolsButton
            }
            Text(controller.poseText)
                .font(.caption.monospacedDigit())
            if controller.hasTapResult {
                Text(controller.selected).font(.caption.weight(.medium))
            } else if !controller.aligned && !controller.status.isEmpty {
                Text(controller.status).font(.caption).foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth:.infinity,alignment:.leading)
        .padding(.horizontal,12).padding(.bottom,8)
        .background(.regularMaterial,in:RoundedRectangle(cornerRadius:16))
    }

    private var detailsPanel: some View {
        VStack(alignment:.leading,spacing:6) {
            HStack(spacing:6) {
                Text(controller.reading).font(.headline.monospacedDigit())
                Spacer(minLength:4)
                detailsToggle
            }
            Text(controller.poseText).font(.caption.monospacedDigit())
            if !controller.selected.isEmpty && controller.aligned {
                Text(controller.selected).font(.subheadline)
            }
            if controller.sampleCount>0 {
                if controller.showsHeatmap {
                    HStack {
                        Text("\(controller.heatRange.lowerBound) dBm")
                        LinearGradient(colors:[.red,.yellow,.green],startPoint:.leading,endPoint:.trailing)
                            .frame(height:6).clipShape(Capsule())
                        Text("\(controller.heatRange.upperBound) dBm")
                    }.font(.caption.monospacedDigit())
                }
                Text("\(controller.sampleCount) readings · \(controller.showsHeatmap ? "Floor heatmap" : "Heatmap hidden")")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                Text("Import a survey to see floor coverage.").font(.caption)
            }
            Text(controller.status).font(.caption).foregroundStyle(.secondary)
            HStack {
                locateButton
                Button("Reset",action:controller.reset).buttonStyle(.bordered)
            }
        }
        .padding(.horizontal,14).padding(.bottom,12)
        .frame(maxWidth:500,alignment:.leading)
        .background(.regularMaterial,in:RoundedRectangle(cornerRadius:18))
    }

}
struct CameraView: UIViewRepresentable {
    let controller: ExplorerController
    func makeUIView(context:Context) -> ARView {controller.start();return controller.view}
    func updateUIView(_ uiView:ARView,context:Context) {}
}
