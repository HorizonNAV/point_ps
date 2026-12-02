"""Dark UI palette and Qt stylesheet."""

BG = "#0a0f15"
PANEL = "#101820"
PANEL_RAISED = "#17212c"
PANEL_HOVER = "#1c2936"
BORDER = "#263544"
BORDER_SOFT = "#1c2835"
TEXT = "#dbe6f0"
TEXT_SOFT = "#afbdcc"
MUTED = "#7b8da1"
ACCENT = "#58d6ba"
ACCENT_DARK = "#173e36"
ORANGE = "#ffb154"
DANGER = "#ef7782"
VIEW_BG_TOP = "#0b1118"
VIEW_BG_BOTTOM = "#15212c"

APP_STYLESHEET = f"""
* {{
    outline: none;
}}
QMainWindow, QDialog {{
    background: {BG};
    color: {TEXT};
}}
QWidget {{
    color: {TEXT};
    font-size: 10pt;
}}
QMenuBar {{
    background: {BG};
    color: {TEXT_SOFT};
    border-bottom: 1px solid {BORDER_SOFT};
    padding: 2px 8px;
}}
QMenuBar::item {{
    background: transparent;
    padding: 5px 10px;
    border-radius: 4px;
}}
QMenuBar::item:selected {{
    background: {PANEL_RAISED};
    color: {TEXT};
}}
QMenu {{
    background: {PANEL_RAISED};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 6px;
}}
QMenu::item {{
    padding: 7px 28px 7px 26px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background: {PANEL_HOVER};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 5px 10px;
}}
QToolBar {{
    background: {PANEL};
    border: none;
    border-bottom: 1px solid {BORDER_SOFT};
    spacing: 3px;
    padding: 7px 10px;
}}
QToolBar::separator {{
    background: {BORDER_SOFT};
    width: 1px;
    margin: 7px 8px;
}}
QToolButton {{
    background: transparent;
    color: {TEXT_SOFT};
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 9px;
    margin: 0px;
    font-size: 9.5pt;
}}
QToolButton:hover {{
    background: {PANEL_HOVER};
    color: {TEXT};
}}
QToolButton:pressed {{
    background: {ACCENT_DARK};
}}
QToolButton:checked {{
    background: {ACCENT_DARK};
    color: {ACCENT};
    border: 1px solid #2c6659;
}}
QToolButton:disabled {{
    color: #4d5b69;
}}
QPushButton {{
    background: {PANEL_RAISED};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 7px 11px;
    min-height: 16px;
}}
QPushButton:hover {{
    background: {PANEL_HOVER};
    border-color: #385064;
}}
QPushButton:pressed {{
    background: #111b25;
}}
QPushButton:disabled {{
    color: #566574;
    background: #121a22;
    border-color: {BORDER_SOFT};
}}
QPushButton[role="primary"] {{
    background: {ACCENT_DARK};
    color: {ACCENT};
    border: 1px solid #2d6a5c;
    font-weight: 600;
}}
QPushButton[role="primary"]:hover {{
    background: #1c4c41;
    border-color: #3b8472;
}}
QPushButton[role="primary"]:disabled {{
    background: #111b20;
    color: #4d5f63;
    border-color: #223038;
}}
QPushButton[role="danger"] {{
    background: #2b1a1f;
    color: {DANGER};
    border: 1px solid #56313a;
}}
QPushButton[role="danger"]:hover {{
    background: #3a2229;
    border-color: #74404b;
}}
QPushButton[role="danger"]:disabled {{
    background: #171519;
    color: #5b4a4e;
    border-color: #2a2429;
}}
QPushButton[role="ghost"] {{
    background: transparent;
    border: 1px solid {BORDER_SOFT};
    color: {TEXT_SOFT};
}}
QPushButton[role="ghost"]:hover {{
    background: {PANEL_RAISED};
    color: {TEXT};
}}
QPushButton[role="ghost"]:disabled {{
    background: transparent;
    color: #4c5a67;
    border-color: {BORDER_SOFT};
}}
QLabel {{
    background: transparent;
}}
QLabel[role="title"] {{
    color: {TEXT};
    font-size: 16pt;
    font-weight: 600;
}}
QLabel[role="subtitle"] {{
    color: {MUTED};
    font-size: 9pt;
}}
QLabel[role="section"] {{
    color: {TEXT};
    font-size: 10.5pt;
    font-weight: 600;
}}
QLabel[role="muted"] {{
    color: {MUTED};
    font-size: 9pt;
}}
QLabel[role="stat"] {{
    color: {TEXT};
    font-size: 14pt;
    font-weight: 600;
}}
QLabel[role="key"] {{
    color: {MUTED};
    font-size: 9pt;
}}
QLabel[role="value"] {{
    color: {TEXT_SOFT};
    font-size: 9pt;
}}
QLabel[role="accent"] {{
    color: {ACCENT};
}}
QLabel[role="warning"] {{
    color: {ORANGE};
}}
QFrame[role="section"] {{
    background: transparent;
    border-top: 1px solid {BORDER_SOFT};
}}
QFrame[role="card"] {{
    background: {PANEL};
    border: 1px solid {BORDER_SOFT};
    border-radius: 8px;
}}
QScrollArea {{
    border: none;
    background: {PANEL};
}}
QScrollArea > QWidget > QWidget {{
    background: {PANEL};
}}
QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #334150;
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: #465668;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 9px;
}}
QScrollBar::handle:horizontal {{
    background: #334150;
    border-radius: 4px;
    min-width: 28px;
}}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background: #0d151d;
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 3px 7px;
    min-height: 22px;
    selection-background-color: {ACCENT_DARK};
}}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{
    border-color: #3a4e61;
}}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {{
    color: #4c5a67;
    background: #0b1117;
    border-color: #18222b;
}}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
    border-color: #4c9d8b;
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background: {PANEL_RAISED};
    color: {TEXT};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT_DARK};
    selection-color: {ACCENT};
    padding: 4px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    background: {PANEL_RAISED};
    border: none;
    width: 14px;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background: {PANEL_HOVER};
}}
QSlider::groove:horizontal {{
    height: 3px;
    background: {BORDER};
    border-radius: 1px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 1px;
}}
QSlider::handle:horizontal {{
    background: {TEXT};
    width: 11px;
    height: 11px;
    margin: -5px 0;
    border-radius: 6px;
}}
QSlider::handle:horizontal:hover {{
    background: white;
}}
QCheckBox {{
    color: {TEXT_SOFT};
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1px solid #3a4b5c;
    border-radius: 4px;
    background: #0d151d;
}}
QCheckBox::indicator:hover {{
    border-color: #4b6277;
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    image: none;
}}
QStatusBar {{
    background: {BG};
    color: {MUTED};
    border-top: 1px solid {BORDER_SOFT};
    font-size: 9pt;
}}
QStatusBar::item {{
    border: none;
}}
QToolTip {{
    background: #1b2733;
    color: {TEXT};
    border: 1px solid #334558;
    padding: 5px 7px;
}}
QProgressDialog {{
    background: {PANEL};
    color: {TEXT};
}}
QProgressBar {{
    background: #0d151d;
    border: 1px solid {BORDER};
    border-radius: 4px;
    text-align: center;
    color: {TEXT};
    height: 8px;
}}
QProgressBar::chunk {{
    background: {ACCENT};
    border-radius: 3px;
}}
QSplitter::handle {{
    background: {BORDER_SOFT};
    width: 1px;
}}
QMessageBox {{
    background: {PANEL};
}}
QDialogButtonBox QPushButton {{
    min-width: 74px;
}}
"""
