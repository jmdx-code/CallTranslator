"""Capture real rendered PySide6 UI screenshots for M7 walkthrough & tutorial verification."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def pump(app, secs: float = 0.25) -> None:
    end = time.monotonic() + secs
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.015)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture real rendered PySide6 UI screenshots.")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "bench" / "results" / "ui_screenshots"),
        help="Output directory for captured PNG screenshots.",
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ct_ui_screenshots_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        os.environ["CALL_TRANSLATOR_DATA_DIR"] = str(tmp_path / "data")
        os.environ["CALL_TRANSLATOR_CACHE_DIR"] = str(tmp_path / "cache")

        from call_translator.core.portable import bootstrap_portable_env

        bootstrap_portable_env(ensure_dirs=True, strict=False)

        from PySide6.QtWidgets import QApplication

        from call_translator.core.compliance import configure_offline_env, install_f5_stubs
        from call_translator.core.config import AppConfig
        from call_translator.core.types import (
            Direction,
            ModelTier,
            PendingConfirmation,
            PipelineState,
            SubtitleRecord,
            TelemetrySnapshot,
            UtteranceEvent,
        )
        from call_translator.pipeline.session import TranslationSession
        from call_translator.text.glossary import GlossaryEntry, GlossaryStore, get_glossary_path_for_pair
        from call_translator.ui.glossary_dialog import GlossaryEditorDialog
        from call_translator.ui.main_window import MainWindow
        from call_translator.ui.model_manager_dialog import ModelManagerDialog
        from call_translator.ui.theme import apply_studio_theme

        install_f5_stubs()
        configure_offline_env(True)
        app = QApplication(sys.argv[:1])
        apply_studio_theme(app)

        glossary_zh_my = GlossaryStore()
        cfg = AppConfig()
        session = TranslationSession(config=cfg, glossary=glossary_zh_my)

        win = MainWindow(session=session)
        win._idle_vram_timer.stop()
        win.resize(1340, 880)
        win.show()
        pump(app, 0.35)

        # 1. Default zh <-> my Main Window
        win._on_state_changed(PipelineState.RUNNING, "实时双向翻译运行中（旗舰档 · 中文 ↔ 缅语）")
        win._on_telemetry_received(
            TelemetrySnapshot(
                state=PipelineState.RUNNING,
                tier=ModelTier.FLAGSHIP,
                gpu_total_mib=8188,
                gpu_used_mib=4620,
                gpu_process_mib=3680,
                gpu_budget_mib=4915,
                dir_a_e2e_ms=1890.0,
                dir_b_e2e_ms=760.0,
                echo_dropped_count=1,
                message="运行中",
            )
        )

        rec_my_1 = SubtitleRecord(
            utterance_id="demo_my_1",
            direction=Direction.DIR_B_MY_TO_ZH,
            speaker="Caller",
            source_text="မင်္ဂလာပါ၊ ရန်ကုန်ဂိုဒေါင်ကို ပစ္စည်းတွေ ရောက်ပါပြီလား။",
            translated_text="您好，货物已经送到仰光仓库了吗？",
            src_lang="my",
            tgt_lang="zh",
            e2e_ms=760.0,
        )
        rec_my_2 = SubtitleRecord(
            utterance_id="demo_my_2",
            direction=Direction.DIR_A_ZH_TO_MY,
            speaker="You",
            source_text="你好，一共五十箱，总金额三千五百美元，明天下午两点前发到仰光仓库。",
            translated_text="မင်္ဂလာပါ၊ စုစုပေါင်း သေတ္တာ ၅၀ ဖြစ်ပြီး စုစုပေါင်းငွေပမာဏက US$3,500 ပါ။ မနက်ဖြန် နေ့လယ် ၂ နာရီမတိုင်ခင် ရန်ကုန်ဂိုဒေါင်ကို ပို့ပေးပါမယ်။",
            back_translation="您好，总共50箱，总金额3500美元，明天下午2点前发到仰光仓库。",
            src_lang="zh",
            tgt_lang="my",
            e2e_ms=1890.0,
        )
        win._on_subtitle_received(rec_my_1)
        win._on_utterance_received(
            UtteranceEvent(
                utterance_id="demo_my_1",
                direction=Direction.DIR_B_MY_TO_ZH,
                src_text=rec_my_1.source_text,
                tgt_text=rec_my_1.translated_text,
                src_lang="my",
                tgt_lang="zh",
                vad_ms=4.0,
                asr_ms=29.0,
                mt_ms=410.0,
                e2e_ms=760.0,
            )
        )
        win._on_subtitle_received(rec_my_2)
        win._on_utterance_received(
            UtteranceEvent(
                utterance_id="demo_my_2",
                direction=Direction.DIR_A_ZH_TO_MY,
                src_text=rec_my_2.source_text,
                tgt_text=rec_my_2.translated_text,
                back_translation=rec_my_2.back_translation,
                src_lang="zh",
                tgt_lang="my",
                glossary_hits=["仰光->ရန်ကုန်"],
                vad_ms=5.0,
                asr_ms=360.0,
                mt_ms=610.0,
                tts_ms=915.0,
                e2e_ms=1890.0,
            )
        )

        win.chk_confirm_before_speak.setChecked(True)
        win._on_pending_added(
            PendingConfirmation(
                utterance_id="confirm_my_01",
                epoch=0,
                zh_source="这个价格已经包含清关费了，外箱标签会写型号A200。",
                en_pivot="This price already includes customs clearance fee, and the outer box label will show Model A200.",
                my_translated="ဒီဈေးနှုန်းထဲမှာ အကောက်ခွန်ရှင်းလင်းခ ပါဝင်ပြီးသားဖြစ်ပြီး အပြင်ဘက်တံဆိပ်မှာ မော်ဒယ် A200 လို့ ရေးထားပါမယ်။",
                tts_input_text="ဒီဈေးနှုန်းထဲမှာ အကောက်ခွန်ရှင်းလင်းခ ပါဝင်ပြီးသားဖြစ်ပြီး အပြင်ဘက်တံဆိပ်မှာ မော်ဒယ် အေ နှစ်ရာ လို့ ရေးထားပါမယ်။",
                back_translation="这个价格已经包含清关费，外箱标签上会写型号A200。",
                src_lang="zh",
                tgt_lang="my",
                glossary_hits=["清关费->အကောက်ခွန်ရှင်းလင်းခ", "型号A200->မော်ဒယ် A200"],
            )
        )
        pump(app, 0.35)
        win.grab().save(str(out_dir / "01_main_window_zh_my.png"))
        print("Saved 01_main_window_zh_my.png")

        # 2. Dynamically switch language pair to zh <-> en via real combo box
        win._on_confirmation_resolved("confirm_my_01", "approved")
        win._clear_session_feed()
        en_idx = win.combo_remote_lang.findData("en")
        if en_idx < 0:
            raise RuntimeError("combo_remote_lang missing 'en'")
        win.combo_remote_lang.setCurrentIndex(en_idx)
        win._overlay.resize(760, 250)
        win._overlay.show()
        pump(app, 0.25)

        win._on_state_changed(PipelineState.RUNNING, "实时双向翻译运行中（旗舰档 · 中文 ↔ 英语）")
        win._on_telemetry_received(
            TelemetrySnapshot(
                state=PipelineState.RUNNING,
                tier=ModelTier.FLAGSHIP,
                gpu_total_mib=8188,
                gpu_used_mib=3410,
                gpu_process_mib=2480,
                gpu_budget_mib=4915,
                dir_a_e2e_ms=1120.0,
                dir_b_e2e_ms=640.0,
                echo_dropped_count=0,
                message="运行中",
            )
        )

        rec_en_1 = SubtitleRecord(
            utterance_id="demo_en_1",
            direction=Direction.DIR_B_MY_TO_ZH,
            speaker="Caller",
            source_text="Hello, has the shipment arrived at Terminal 2 yet?",
            translated_text="您好，这批货物已经送到二号航站楼了吗？",
            src_lang="en",
            tgt_lang="zh",
            e2e_ms=640.0,
        )
        rec_en_2 = SubtitleRecord(
            utterance_id="demo_en_2",
            direction=Direction.DIR_A_ZH_TO_MY,
            speaker="You",
            source_text="已经清关完毕，下午三点半前送到二号航站楼。",
            translated_text="Customs clearance is complete, and it will arrive at Terminal 2 before 3:30 PM.",
            back_translation="清关已经完成，将在下午3点半前送达二号航站楼。",
            src_lang="zh",
            tgt_lang="en",
            e2e_ms=1120.0,
        )
        win._on_subtitle_received(rec_en_1)
        win._on_utterance_received(
            UtteranceEvent(
                utterance_id="demo_en_1",
                direction=Direction.DIR_B_MY_TO_ZH,
                src_text=rec_en_1.source_text,
                tgt_text=rec_en_1.translated_text,
                src_lang="en",
                tgt_lang="zh",
                vad_ms=4.0,
                asr_ms=260.0,
                mt_ms=376.0,
                e2e_ms=640.0,
            )
        )
        win._on_subtitle_received(rec_en_2)
        win._on_utterance_received(
            UtteranceEvent(
                utterance_id="demo_en_2",
                direction=Direction.DIR_A_ZH_TO_MY,
                src_text=rec_en_2.source_text,
                tgt_text=rec_en_2.translated_text,
                back_translation=rec_en_2.back_translation,
                src_lang="zh",
                tgt_lang="en",
                glossary_hits=["二号航站楼->Terminal 2"],
                vad_ms=4.0,
                asr_ms=240.0,
                mt_ms=410.0,
                tts_ms=466.0,
                e2e_ms=1120.0,
            )
        )
        win._on_pending_added(
            PendingConfirmation(
                utterance_id="confirm_en_01",
                epoch=1,
                zh_source="请确认三千五百美元清关费已经到账，我们马上放行。",
                en_pivot="",
                my_translated="Please confirm the $3,500 customs clearance fee has been received, and we will release it right away.",
                tts_input_text="Please confirm the $3,500 customs clearance fee has been received, and we will release it right away.",
                back_translation="请确认已收到3500美元清关费，我们将立即放行。",
                src_lang="zh",
                tgt_lang="en",
                glossary_hits=["清关费->customs clearance fee"],
            )
        )
        pump(app, 0.35)
        win.grab().save(str(out_dir / "02_main_window_zh_en_switched.png"))
        print("Saved 02_main_window_zh_en_switched.png")

        # 3. SubtitleOverlay showing dynamic en -> zh / zh -> en prefixes
        win._overlay.resize(760, 270)
        win._overlay.set_running_state(True, busy=False)
        win._overlay.show()
        pump(app, 0.30)
        win._overlay.grab().save(str(out_dir / "03_subtitle_overlay_zh_en.png"))
        win._overlay.hide()
        print("Saved 03_subtitle_overlay_zh_en.png")

        # 4. ModelManagerDialog for zh <-> en
        mm_dlg = ModelManagerDialog(
            config=win._session.config,
            local_lang="zh",
            remote_lang="en",
            listen_only=False,
            parent=win,
        )
        mm_dlg.resize(960, 740)
        mm_dlg.show()
        pump(app, 0.30)
        mm_dlg.grab().save(str(out_dir / "04_model_manager_zh_en.png"))
        mm_dlg.close()
        print("Saved 04_model_manager_zh_en.png")

        # 5. GlossaryEditorDialog for zh <-> en pair
        pair_glossary = GlossaryStore(
            entries=[
                GlossaryEntry(
                    src_term="清关费",
                    tgt_term="customs clearance fee",
                    direction="zh->en",
                    enabled=True,
                    note="外贸高频专词",
                ),
                GlossaryEntry(
                    src_term="二号航站楼",
                    tgt_term="Terminal 2",
                    direction="zh->en",
                    enabled=True,
                    note="接机/交货地点",
                ),
                GlossaryEntry(
                    src_term="Terminal 2",
                    tgt_term="二号航站楼",
                    direction="en->zh",
                    enabled=True,
                    note="对方来话术语锁定",
                ),
            ]
        )
        g_dlg = GlossaryEditorDialog(
            pair_glossary,
            glossary_path=get_glossary_path_for_pair("zh", "en"),
            local_lang="zh",
            remote_lang="en",
            parent=win,
        )
        g_dlg.resize(900, 640)
        g_dlg.edit_test_input.setText("请确认清关费和二号航站楼交货时间")
        g_dlg.show()
        pump(app, 0.30)
        g_dlg.grab().save(str(out_dir / "05_glossary_dialog_zh_en.png"))
        g_dlg.close()
        print("Saved 05_glossary_dialog_zh_en.png")

        win.close()
        pump(app, 0.1)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
