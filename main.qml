import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts

ApplicationWindow {
    id: root
    visible: true
    width: 1180
    height: 720
    title: "Rechteckmessung mit OpenCV"

    property int backgroundThreshold: 25
    property int closingSize: 7
    property real areaValue: 0.01

    RowLayout {
        anchors.fill: parent
        spacing: 12

        Pane {
            Layout.preferredWidth: 260
            Layout.fillHeight: true

            ColumnLayout {
                width: parent.width
                spacing: 10

                Label {
                    text: "Einstellungen"
                    font.pixelSize: 20
                    font.bold: true
                }

                Label { text: "Kamera" }
                ComboBox {
                    id: cameraCombo
                    Layout.fillWidth: true
                    model: [
                        { label: "realsense", kind: "realsense" },
                        { label: "webcam", kind: "webcam" },
                        { label: "pylon (Industriekamera)", kind: "pylon" }
                    ]
                    textRole: "label"
                    valueRole: "kind"
                    onActivated: measurement.select_camera(currentValue)
                }

                Button {
                    Layout.fillWidth: true
                    text: "Erkennung starten"
                    onClicked: measurement.detect()
                }

                Label {
                    text: "Beispielbilder"
                    font.bold: true
                }
                ComboBox {
                    id: exampleCombo
                    Layout.fillWidth: true
                    model: measurement.exampleImages
                }
                Button {
                    Layout.fillWidth: true
                    text: "Beispielbild untersuchen"
                    enabled: exampleCombo.currentIndex >= 0
                    onClicked: measurement.detect_example(exampleCombo.currentIndex)
                }
                Button {
                    Layout.fillWidth: true
                    text: "Bilddatei oeffnen"
                    onClicked: fileDialog.open()
                }

                Label { text: "Hintergrund-Kontrastgrenze" }
                Slider {
                    Layout.fillWidth: true
                    from: 5
                    to: 80
                    value: backgroundThreshold
                    onMoved: {
                        backgroundThreshold = Math.round(value)
                        measurement.set_background_threshold(backgroundThreshold)
                    }
                }
                Label { text: backgroundThreshold.toString() }

                Label { text: "Lueckenschluss (px)" }
                Slider {
                    Layout.fillWidth: true
                    from: 1
                    to: 31
                    stepSize: 2
                    value: closingSize
                    onMoved: {
                        closingSize = Math.round(value)
                        measurement.set_closing_size(closingSize)
                    }
                }
                Label { text: closingSize.toString() }
                Label {
                    text: "Kleiner = besser getrennte Tücher"
                    font.pixelSize: 11
                }

                Label { text: "Minimale Objektflaeche" }
                Slider {
                    Layout.fillWidth: true
                    from: 0.001
                    to: 0.20
                    value: areaValue
                    stepSize: 0.001
                    onMoved: {
                        areaValue = value
                        measurement.set_min_area_ratio(areaValue)
                    }
                }

                MenuSeparator { Layout.fillWidth: true }

                Label {
                    text: "Status"
                    font.bold: true
                }
                Label {
                    id: statusLabel
                    Layout.fillWidth: true
                    text: measurement.status
                    wrapMode: Text.Wrap
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 8

            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 8

                GroupBox {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    title: "Livebild"

                    Image {
                        anchors.fill: parent
                        source: measurement.liveUrl
                        fillMode: Image.PreserveAspectFit
                        cache: false
                    }
                }

                GroupBox {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 220
                    title: "Tuchkontur"

                    Image {
                        anchors.fill: parent
                        source: measurement.maskUrl
                        fillMode: Image.PreserveAspectFit
                        cache: false
                    }
                }
            }

            ColumnLayout {
                Layout.preferredWidth: 300
                Layout.minimumWidth: 270
                Layout.fillHeight: true
                spacing: 8

                GroupBox {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 155
                    title: "Originalmuster"

                    ColumnLayout {
                        anchors.fill: parent
                        spacing: 2

                        RowLayout {
                            Layout.fillWidth: true
                            Label {
                                text: "Gruen: erkannter Bereich"
                                font.pixelSize: 10
                                Layout.fillWidth: true
                            }
                            Button {
                                text: "Vergrößern"
                                onClicked: patternDialog.open()
                            }
                        }

                        Image {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            source: measurement.patternUrl
                            fillMode: Image.PreserveAspectFit
                            cache: false
                        }
                    }
                }

                Dialog {
                    id: patternDialog
                    title: "Originalmuster und erkannter Bereich"
                    modal: true
                    anchors.centerIn: Overlay.overlay
                    width: Math.min(root.width * 0.9, 1500)
                    height: root.height * 0.8
                    standardButtons: Dialog.Close

                    contentItem: Image {
                        source: measurement.patternUrl
                        fillMode: Image.PreserveAspectFit
                        cache: false
                    }
                }

                GroupBox {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    title: "Tuchmaße"

                    ColumnLayout {
                        anchors.fill: parent
                        spacing: 6

                        Label {
                            Layout.fillWidth: true
                            text: measurement.measurements.length + " erkannt"
                            font.bold: true
                        }

                        Label {
                            Layout.fillWidth: true
                            text: measurement.idealDimensions
                            font.pixelSize: 11
                            wrapMode: Text.Wrap
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Label {
                                text: "Tuch"
                                Layout.preferredWidth: 66
                                font.bold: true
                            }
                            Label {
                                text: "Breite"
                                Layout.fillWidth: true
                                font.bold: true
                            }
                            Label {
                                text: "Hoehe"
                                Layout.fillWidth: true
                                font.bold: true
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            height: 1
                            color: "#9aa4b2"
                        }

                        ListView {
                            id: measurementList
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true
                            spacing: 2
                            model: measurement.measurements

                            delegate: Rectangle {
                                required property var modelData
                                required property int index
                                width: measurementList.width
                                height: 34
                                    + (modelData.agreement.length > 0 ? 20 : 0)
                                    + 20
                                    + (modelData.warning.length > 0 ? 32 : 0)
                                color: modelData.warning.length > 0
                                    ? "#ffe2e2"
                                    : (index % 2 === 0 ? "#eef2f7" : "#ffffff")

                                ColumnLayout {
                                    anchors.fill: parent
                                    spacing: 0

                                    RowLayout {
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: 34
                                        Layout.leftMargin: 4
                                        Layout.rightMargin: 4
                                        spacing: 4

                                        Label {
                                            text: modelData.name
                                            Layout.preferredWidth: 66
                                            elide: Text.ElideRight
                                        }
                                        Label {
                                            text: modelData.width
                                            Layout.fillWidth: true
                                            elide: Text.ElideRight
                                        }
                                        Label {
                                            text: modelData.height
                                            Layout.fillWidth: true
                                            elide: Text.ElideRight
                                        }
                                    }

                                    Label {
                                        visible: modelData.agreement.length > 0
                                        text: "Musteruebereinstimmung: " + modelData.agreement
                                        color: "#334155"
                                        font.pixelSize: 11
                                        Layout.fillWidth: true
                                        Layout.leftMargin: 4
                                        elide: Text.ElideRight
                                    }

                                    Label {
                                        text: "Bewertung: " + modelData.classification
                                        color: modelData.classification === "Gutteil"
                                            ? "#15803d"
                                            : "#b00020"
                                        font.bold: true
                                        font.pixelSize: 11
                                        Layout.fillWidth: true
                                        Layout.leftMargin: 4
                                    }

                                    Label {
                                        visible: modelData.warning.length > 0
                                        text: "WARNUNG: " + modelData.warning
                                        color: "#b00020"
                                        font.bold: true
                                        font.pixelSize: 11
                                        Layout.fillWidth: true
                                        Layout.leftMargin: 4
                                        wrapMode: Text.Wrap
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    FileDialog {
        id: fileDialog
        title: "Beispielbild auswählen"
        nameFilters: [
            "BMP (*.bmp)",
            "Bilder (*.bmp *.png *.jpg *.jpeg)",
            "Alle Dateien (*)"
        ]
        onAccepted: measurement.detect_file(selectedFile.toString())
    }

    onClosing: measurement.shutdown()
}
