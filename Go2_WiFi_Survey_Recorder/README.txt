Go2 Wi-Fi Survey Recorder | English Edition (Primary Release)

Use the Mac web interface to drive the Unitree Go2 and record room photos,
robot poses, and Wi-Fi signal strength measured by the Raspberry Pi.

Getting started
1. On a Mac with Python 3.9 or later, extract the entire ZIP file.
2. For live collection, power on the Go2 and Raspberry Pi, connect the Mac
   to the lab Wi-Fi, and start the configured Ubuntu Go2 backend at
   http://192.168.64.2:8080/.
3. Double-click Start.command. The launcher opens the survey page and starts
   the Raspberry Pi Wi-Fi probe over SSH. If prompted, enter the Pi password
   supplied by the lab. Keep the terminal open during collection.
4. The interface and launcher messages appear in English. The Chinese edition is available separately.

Recording a survey
Check that the camera preview updates and that the page shows a Wi-Fi reading
in dBm and a robot position. Click Start recording to collect one sample per
second. Click Stop recording when finished. Each session has its own folder
under recordings/ inside the extracted application folder.

Outside the lab, you can open the interface. Live camera,
pose, and Wi-Fi readings require the lab equipment and network connection.
