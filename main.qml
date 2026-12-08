import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ApplicationWindow {
    visible: true
    width: 1180
    height: 720
    title: "Rechteckmessung mit OpenCV"

    property int saturationThreshold: 45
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
                    model: ["realsense", "webcam"]
                    onActivated: measurement.select_camera(currentText)
                }

                Label { text: "Farbsättigungsgrenzwert" }
                Slider {
                    Layout.fillWidth: true
                    from: 0
                    to: 150
                    value: saturationThreshold
                    onMoved: {
                        saturationThreshold = Math.round(value)
                        measurement.set_saturation_threshold(saturationThreshold)
                    }
                }
                Label { text: saturationThreshold.toString() }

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
                    title: "Schwarz-Weiss-Maske"

                    Image {
                        anchors.fill: parent
                        source: measurement.maskUrl
                        fillMode: Image.PreserveAspectFit
                        cache: false
                    }
                }
            }

            GroupBox {
                Layout.preferredWidth: 300
                Layout.minimumWidth: 270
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
                            color: index % 2 === 0 ? "#eef2f7" : "#ffffff"

                            RowLayout {
                                anchors.fill: parent
                                anchors.leftMargin: 4
                                anchors.rightMargin: 4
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
                        }
                    }
                }
            }
        }
    }

    onClosing: measurement.shutdown()
}
