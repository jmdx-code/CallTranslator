"""PySide6 Studio UI components for CallTranslator."""

from .diagnostics_dialog import AudioDiagnosticsDialog
from .glossary_dialog import GlossaryEditorDialog
from .main_window import MainWindow, SessionSignalBridge
from .model_manager_dialog import ModelManagerDialog
from .setup_wizard import SetupWizardDialog
from .subtitle_overlay import SubtitleOverlay
from .theme import apply_studio_theme, make_bilingual_font

__all__ = [
    "AudioDiagnosticsDialog",
    "GlossaryEditorDialog",
    "MainWindow",
    "ModelManagerDialog",
    "SessionSignalBridge",
    "SetupWizardDialog",
    "SubtitleOverlay",
    "apply_studio_theme",
    "make_bilingual_font",
]
