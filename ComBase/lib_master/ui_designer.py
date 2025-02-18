# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'untitledTUQhCW.ui'
##
## Created by: Qt User Interface Compiler version 6.8.1
##
## WARNING! All changes made in this file will be lost when recompiling UI file!
################################################################################

from PySide6.QtCore import (QCoreApplication, QDate, QDateTime, QLocale,
    QMetaObject, QObject, QPoint, QRect,
    QSize, QTime, QUrl, Qt)
from PySide6.QtGui import (QBrush, QColor, QConicalGradient, QCursor,
    QFont, QFontDatabase, QGradient, QIcon,
    QImage, QKeySequence, QLinearGradient, QPainter,
    QPalette, QPixmap, QRadialGradient, QTransform)
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QGridLayout,
    QLabel, QPlainTextEdit, QPushButton, QSizePolicy,
    QSpinBox, QTextEdit, QVBoxLayout, QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(540, 720)
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(Dialog.sizePolicy().hasHeightForWidth())
        Dialog.setSizePolicy(sizePolicy)
        Dialog.setMinimumSize(QSize(540, 720))
        Dialog.setMaximumSize(QSize(540, 720))
        self.dirnameText = QPlainTextEdit(Dialog)
        self.dirnameText.setObjectName(u"dirnameText")
        self.dirnameText.setGeometry(QRect(90, 50, 161, 31))
        self.label_2 = QLabel(Dialog)
        self.label_2.setObjectName(u"label_2")
        self.label_2.setGeometry(QRect(0, 50, 81, 31))
        font = QFont()
        font.setPointSize(16)
        self.label_2.setFont(font)
        self.label_2.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)
        self.gridLayoutWidget = QWidget(Dialog)
        self.gridLayoutWidget.setObjectName(u"gridLayoutWidget")
        self.gridLayoutWidget.setGeometry(QRect(10, 140, 241, 91))
        self.gridLayout = QGridLayout(self.gridLayoutWidget)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.recordButton = QPushButton(self.gridLayoutWidget)
        self.recordButton.setObjectName(u"recordButton")

        self.gridLayout.addWidget(self.recordButton, 0, 0, 1, 1)

        self.markButton = QPushButton(self.gridLayoutWidget)
        self.markButton.setObjectName(u"markButton")

        self.gridLayout.addWidget(self.markButton, 0, 1, 1, 1)

        self.compressButton = QPushButton(self.gridLayoutWidget)
        self.compressButton.setObjectName(u"compressButton")

        self.gridLayout.addWidget(self.compressButton, 0, 2, 1, 1)

        self.deleteButton = QPushButton(self.gridLayoutWidget)
        self.deleteButton.setObjectName(u"deleteButton")

        self.gridLayout.addWidget(self.deleteButton, 1, 1, 1, 1)

        self.restartBotton = QPushButton(self.gridLayoutWidget)
        self.restartBotton.setObjectName(u"restartBotton")

        self.gridLayout.addWidget(self.restartBotton, 1, 2, 1, 1)

        self.previewButton = QPushButton(self.gridLayoutWidget)
        self.previewButton.setObjectName(u"previewButton")

        self.gridLayout.addWidget(self.previewButton, 1, 0, 1, 1)

        self.label_4 = QLabel(Dialog)
        self.label_4.setObjectName(u"label_4")
        self.label_4.setGeometry(QRect(0, 90, 81, 31))
        self.label_4.setFont(font)
        self.label_4.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)
        self.markText = QPlainTextEdit(Dialog)
        self.markText.setObjectName(u"markText")
        self.markText.setGeometry(QRect(90, 90, 161, 31))
        self.timeText = QLabel(Dialog)
        self.timeText.setObjectName(u"timeText")
        self.timeText.setGeometry(QRect(320, 10, 121, 31))
        font1 = QFont()
        font1.setPointSize(20)
        font1.setBold(True)
        self.timeText.setFont(font1)
        self.timeText.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.dateText = QLabel(Dialog)
        self.dateText.setObjectName(u"dateText")
        self.dateText.setGeometry(QRect(130, 10, 181, 31))
        font2 = QFont()
        font2.setFamilies([u"Segoe UI"])
        font2.setPointSize(16)
        font2.setBold(True)
        font2.setItalic(False)
        self.dateText.setFont(font2)
        self.dateText.setStyleSheet(u"font: 8pt \"Segoe UI\";\n"
"font: 10pt \"Segoe UI\";\n"
"font: 11pt \"Segoe UI\";\n"
"font: 700 11pt \"Segoe UI\";\n"
"font: 18pt \"Segoe UI\";\n"
"font: 20pt \"Segoe UI\";\n"
"font: 16pt \"Segoe UI\";\n"
"font: 700 18pt \"Segoe UI\";\n"
"font: 700 16pt \"Segoe UI\";")
        self.dateText.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.statusText = QTextEdit(Dialog)
        self.statusText.setObjectName(u"statusText")
        self.statusText.setGeometry(QRect(10, 580, 521, 131))
        self.statusText.setAutoFillBackground(False)
        self.logText = QTextEdit(Dialog)
        self.logText.setObjectName(u"logText")
        self.logText.setGeometry(QRect(10, 250, 521, 321))
        self.verticalLayoutWidget = QWidget(Dialog)
        self.verticalLayoutWidget.setObjectName(u"verticalLayoutWidget")
        self.verticalLayoutWidget.setGeometry(QRect(356, 52, 61, 171))
        self.verticalLayout = QVBoxLayout(self.verticalLayoutWidget)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.verticalLayout.setContentsMargins(0, 0, 0, 0)
        self.checkBox_720p = QCheckBox(self.verticalLayoutWidget)
        self.checkBox_720p.setObjectName(u"checkBox_720p")

        self.verticalLayout.addWidget(self.checkBox_720p)

        self.checkBox_1080p = QCheckBox(self.verticalLayoutWidget)
        self.checkBox_1080p.setObjectName(u"checkBox_1080p")

        self.verticalLayout.addWidget(self.checkBox_1080p)

        self.checkBox_1440p = QCheckBox(self.verticalLayoutWidget)
        self.checkBox_1440p.setObjectName(u"checkBox_1440p")

        self.verticalLayout.addWidget(self.checkBox_1440p)

        self.checkBox_1536p = QCheckBox(self.verticalLayoutWidget)
        self.checkBox_1536p.setObjectName(u"checkBox_1536p")

        self.verticalLayout.addWidget(self.checkBox_1536p)

        self.checkBox_2160p = QCheckBox(self.verticalLayoutWidget)
        self.checkBox_2160p.setObjectName(u"checkBox_2160p")

        self.verticalLayout.addWidget(self.checkBox_2160p)

        self.checkBox_3072p = QCheckBox(self.verticalLayoutWidget)
        self.checkBox_3072p.setObjectName(u"checkBox_3072p")

        self.verticalLayout.addWidget(self.checkBox_3072p)

        self.verticalLayoutWidget_2 = QWidget(Dialog)
        self.verticalLayoutWidget_2.setObjectName(u"verticalLayoutWidget_2")
        self.verticalLayoutWidget_2.setGeometry(QRect(276, 142, 61, 81))
        self.verticalLayout_2 = QVBoxLayout(self.verticalLayoutWidget_2)
        self.verticalLayout_2.setObjectName(u"verticalLayout_2")
        self.verticalLayout_2.setContentsMargins(0, 0, 0, 0)
        self.checkBox_5hz = QCheckBox(self.verticalLayoutWidget_2)
        self.checkBox_5hz.setObjectName(u"checkBox_5hz")

        self.verticalLayout_2.addWidget(self.checkBox_5hz)

        self.checkBox_15hz = QCheckBox(self.verticalLayoutWidget_2)
        self.checkBox_15hz.setObjectName(u"checkBox_15hz")

        self.verticalLayout_2.addWidget(self.checkBox_15hz)

        self.checkBox_30hz = QCheckBox(self.verticalLayoutWidget_2)
        self.checkBox_30hz.setObjectName(u"checkBox_30hz")

        self.verticalLayout_2.addWidget(self.checkBox_30hz)

        self.verticalLayoutWidget_3 = QWidget(Dialog)
        self.verticalLayoutWidget_3.setObjectName(u"verticalLayoutWidget_3")
        self.verticalLayoutWidget_3.setGeometry(QRect(270, 50, 69, 81))
        self.verticalLayout_3 = QVBoxLayout(self.verticalLayoutWidget_3)
        self.verticalLayout_3.setObjectName(u"verticalLayout_3")
        self.verticalLayout_3.setContentsMargins(0, 0, 0, 0)
        self.label_3 = QLabel(self.verticalLayoutWidget_3)
        self.label_3.setObjectName(u"label_3")
        self.label_3.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.verticalLayout_3.addWidget(self.label_3)

        self.spinBox_num_k4a = QSpinBox(self.verticalLayoutWidget_3)
        self.spinBox_num_k4a.setObjectName(u"spinBox_num_k4a")
        self.spinBox_num_k4a.setMinimum(1)
        self.spinBox_num_k4a.setMaximum(10)
        self.spinBox_num_k4a.setSingleStep(1)
        self.spinBox_num_k4a.setValue(2)

        self.verticalLayout_3.addWidget(self.spinBox_num_k4a)

        self.label = QLabel(self.verticalLayoutWidget_3)
        self.label.setObjectName(u"label")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.verticalLayout_3.addWidget(self.label)

        self.spinBox_preview_interval = QSpinBox(self.verticalLayoutWidget_3)
        self.spinBox_preview_interval.setObjectName(u"spinBox_preview_interval")
        self.spinBox_preview_interval.setMinimum(5)
        self.spinBox_preview_interval.setSingleStep(5)

        self.verticalLayout_3.addWidget(self.spinBox_preview_interval)

        self.verticalLayoutWidget_4 = QWidget(Dialog)
        self.verticalLayoutWidget_4.setObjectName(u"verticalLayoutWidget_4")
        self.verticalLayoutWidget_4.setGeometry(QRect(430, 80, 110, 141))
        self.verticalLayout_4 = QVBoxLayout(self.verticalLayoutWidget_4)
        self.verticalLayout_4.setObjectName(u"verticalLayout_4")
        self.verticalLayout_4.setContentsMargins(0, 0, 0, 0)
        self.checkBox_save_ir = QCheckBox(self.verticalLayoutWidget_4)
        self.checkBox_save_ir.setObjectName(u"checkBox_save_ir")

        self.verticalLayout_4.addWidget(self.checkBox_save_ir)

        self.checkBox_origin_depth = QCheckBox(self.verticalLayoutWidget_4)
        self.checkBox_origin_depth.setObjectName(u"checkBox_origin_depth")

        self.verticalLayout_4.addWidget(self.checkBox_origin_depth)

        self.checkBox_aligned_depth = QCheckBox(self.verticalLayoutWidget_4)
        self.checkBox_aligned_depth.setObjectName(u"checkBox_aligned_depth")

        self.verticalLayout_4.addWidget(self.checkBox_aligned_depth)

        self.checkBox_del_src = QCheckBox(self.verticalLayoutWidget_4)
        self.checkBox_del_src.setObjectName(u"checkBox_del_src")

        self.verticalLayout_4.addWidget(self.checkBox_del_src)

        self.label_5 = QLabel(Dialog)
        self.label_5.setObjectName(u"label_5")
        self.label_5.setGeometry(QRect(430, 50, 81, 31))
        self.label_5.setFont(font)
        self.label_5.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)

        self.retranslateUi(Dialog)

        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.label_2.setText(QCoreApplication.translate("Dialog", u"<html><head/><body><p><span style=\" font-size:14pt; font-weight:700;\">DirName</span></p></body></html>", None))
        self.recordButton.setText(QCoreApplication.translate("Dialog", u"Record", None))
        self.markButton.setText(QCoreApplication.translate("Dialog", u"Mark", None))
        self.compressButton.setText(QCoreApplication.translate("Dialog", u"Compress", None))
        self.deleteButton.setText(QCoreApplication.translate("Dialog", u"Delete", None))
        self.restartBotton.setText(QCoreApplication.translate("Dialog", u"Restart", None))
        self.previewButton.setText(QCoreApplication.translate("Dialog", u"Preview", None))
        self.label_4.setText(QCoreApplication.translate("Dialog", u"<html><head/><body><p><span style=\" font-size:14pt; font-weight:700;\">Mark:</span></p></body></html>", None))
        self.timeText.setText(QCoreApplication.translate("Dialog", u"00:00", None))
        self.dateText.setText(QCoreApplication.translate("Dialog", u"2025-01-05 13:24", None))
        self.checkBox_720p.setText(QCoreApplication.translate("Dialog", u"720p", None))
        self.checkBox_1080p.setText(QCoreApplication.translate("Dialog", u"1080p", None))
        self.checkBox_1440p.setText(QCoreApplication.translate("Dialog", u"1440p", None))
        self.checkBox_1536p.setText(QCoreApplication.translate("Dialog", u"1536p", None))
        self.checkBox_2160p.setText(QCoreApplication.translate("Dialog", u"2160p", None))
        self.checkBox_3072p.setText(QCoreApplication.translate("Dialog", u"3072p", None))
        self.checkBox_5hz.setText(QCoreApplication.translate("Dialog", u"5hz", None))
        self.checkBox_15hz.setText(QCoreApplication.translate("Dialog", u"15hz", None))
        self.checkBox_30hz.setText(QCoreApplication.translate("Dialog", u"30hz", None))
        self.label_3.setText(QCoreApplication.translate("Dialog", u"Num K4A", None))
        self.label.setText(QCoreApplication.translate("Dialog", u"Preview ", None))
        self.checkBox_save_ir.setText(QCoreApplication.translate("Dialog", u"IR", None))
        self.checkBox_origin_depth.setText(QCoreApplication.translate("Dialog", u"Origin Depth", None))
        self.checkBox_aligned_depth.setText(QCoreApplication.translate("Dialog", u"Aligned Depth", None))
        self.checkBox_del_src.setText(QCoreApplication.translate("Dialog", u"Remove Source", None))
        self.label_5.setText(QCoreApplication.translate("Dialog", u"<html><head/><body><p><span style=\" font-size:12pt; font-weight:700;\">Save Data</span></p></body></html>", None))
    # retranslateUi

