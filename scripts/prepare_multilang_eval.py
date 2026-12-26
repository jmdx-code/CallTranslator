"""Prepare real-world web-sourced 7-language spoken evaluation dataset (M7 Part A).

Collects diverse real-world spoken utterances for all 7 batch-1 languages:
  en (English), th (Thai), vi (Vietnamese), ja (Japanese),
  ko (Korean), id (Indonesian), ru (Russian)

Each language receives 8 verified 16 kHz mono WAV utterances (56 total):
  - 3 real-world YouTube conversational/vlog/talk clips with verified manual subtitles
    (downloaded via yt-dlp + sliced via ffmpeg)
  - 5 real-world multi-speaker human speech clips (balanced male/female speakers)
    streamed directly from official HuggingFace `google/fleurs` dev archives
    (without polluting host ~/.cache/huggingface)

Outputs under `bench/data/multilang_eval/`:
  - `<lang>/*.wav` (16 kHz, 16-bit mono PCM, 1.5s-15.0s, RMS > 0.005)
  - `manifest.json` (provenance, duration, waveform stats, reference_text, reference_zh)
  - `zh_source_phrases.json` (daily call-style zh -> <lang> prompt set for bidirectional eval)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "bench" / "data" / "multilang_eval"
TMP_DL_DIR = EVAL_DIR / ".tmp_dl"
MANIFEST_PATH = EVAL_DIR / "manifest.json"
ZH_PHRASES_PATH = EVAL_DIR / "zh_source_phrases.json"

TARGET_LANGS: tuple[str, ...] = ("en", "th", "vi", "ja", "ko", "id", "ru")

FLEURS_LANG_MAP: dict[str, str] = {
    "en": "en_us",
    "th": "th_th",
    "vi": "vi_vn",
    "ja": "ja_jp",
    "ko": "ko_kr",
    "id": "id_id",
    "ru": "ru_ru",
}


@dataclass(frozen=True)
class YouTubeClipSpec:
    sample_id: str
    lang: str
    video_id: str
    start_s: float
    end_s: float
    pad_before_s: float
    pad_after_s: float
    reference_text: str
    reference_zh: str
    speaker_hint: str
    topic: str


YOUTUBE_CLIPS: tuple[YouTubeClipSpec, ...] = (
    # English (BBC Learning English real dialogue)
    YouTubeClipSpec(
        sample_id="en_yt_01",
        lang="en",
        video_id="bq6GBbh3uhU",
        start_s=43.920,
        end_s=47.480,
        pad_before_s=0.15,
        pad_after_s=0.20,
        reference_text="After I finish work, I swim in the sea.",
        reference_zh="下班后我去海里游泳。",
        speaker_hint="dialogue_speaker",
        topic="daily_routine",
    ),
    YouTubeClipSpec(
        sample_id="en_yt_02",
        lang="en",
        video_id="bq6GBbh3uhU",
        start_s=207.960,
        end_s=211.280,
        pad_before_s=0.15,
        pad_after_s=0.20,
        reference_text="What about you? What do you do every day?",
        reference_zh="那你呢？你每天都做些什么？",
        speaker_hint="dialogue_speaker",
        topic="daily_routine",
    ),
    YouTubeClipSpec(
        sample_id="en_yt_03",
        lang="en",
        video_id="_5x_h23rXWE",
        start_s=140.480,
        end_s=144.280,
        pad_before_s=0.05,
        pad_after_s=0.05,
        reference_text="What's your favourite kind of sandwich?",
        reference_zh="你最喜欢吃哪种三明治？",
        speaker_hint="dialogue_host",
        topic="lunch_chat",
    ),
    # Thai (Homestay conversation & TEDx talk)
    YouTubeClipSpec(
        sample_id="th_yt_01",
        lang="th",
        video_id="3yJ25R_Ryh8",
        start_s=276.366,
        end_s=282.500,
        pad_before_s=0.10,
        pad_after_s=0.05,
        reference_text="สวัสดีค่ะจองห้องพักไว้สองคืนชื่อวีนาค่ะ",
        reference_zh="您好，我预订了两晚房间，名字叫维娜。",
        speaker_hint="female_guest",
        topic="hotel_booking_call",
    ),
    YouTubeClipSpec(
        sample_id="th_yt_02",
        lang="th",
        video_id="3yJ25R_Ryh8",
        start_s=1035.000,
        end_s=1039.400,
        pad_before_s=0.10,
        pad_after_s=0.10,
        reference_text="ห้องสะอาดมากเลยครับ",
        reference_zh="房间非常干净。",
        speaker_hint="male_guest",
        topic="homestay_dialogue",
    ),
    YouTubeClipSpec(
        sample_id="th_yt_03",
        lang="th",
        video_id="1pRtDpRJZdY",
        start_s=352.454,
        end_s=359.753,
        pad_before_s=0.15,
        pad_after_s=0.15,
        reference_text="ขโมยกระเป๋าคนอื่น ตำรวจจับ ขโมยคนรักคนอื่น ตำรวจไม่จับ แต่ก็ต้องนับว่าผิด",
        reference_zh="偷别人的包会被警察抓，抢别人的爱人警察不抓，但同样算错。",
        speaker_hint="female_speaker",
        topic="relationships_talk",
    ),
    # Vietnamese (Daily food vlog)
    YouTubeClipSpec(
        sample_id="vi_yt_01",
        lang="vi",
        video_id="e7kJI7Fe7Z8",
        start_s=54.566,
        end_s=59.266,
        pad_before_s=0.15,
        pad_after_s=0.15,
        reference_text="buổi sáng ăn như thế này rất là tiện lợi và nhanh",
        reference_zh="早上这样吃非常方便又快捷。",
        speaker_hint="female_vlogger",
        topic="daily_breakfast",
    ),
    YouTubeClipSpec(
        sample_id="vi_yt_02",
        lang="vi",
        video_id="e7kJI7Fe7Z8",
        start_s=99.866,
        end_s=103.933,
        pad_before_s=0.15,
        pad_after_s=0.15,
        reference_text="đây là món hôm nay mình gọi phở gà trộn",
        reference_zh="这就是我今天点的鸡肉拌河粉。",
        speaker_hint="female_vlogger",
        topic="ordering_food",
    ),
    YouTubeClipSpec(
        sample_id="vi_yt_03",
        lang="vi",
        video_id="e7kJI7Fe7Z8",
        start_s=188.666,
        end_s=192.333,
        pad_before_s=0.15,
        pad_after_s=0.15,
        reference_text="tối nay mình ăn cơm trộn Hàn Quốc",
        reference_zh="今天晚上我吃韩式拌饭。",
        speaker_hint="female_vlogger",
        topic="daily_dinner",
    ),
    # Japanese (Morning vlog & conversational podcast)
    YouTubeClipSpec(
        sample_id="ja_yt_01",
        lang="ja",
        video_id="PweksFQGzmI",
        start_s=242.720,
        end_s=248.879,
        pad_before_s=0.15,
        pad_after_s=0.15,
        reference_text="そろそろ、お腹が空いてきたので家に帰ります。",
        reference_zh="肚子差不多饿了，我要回家了。",
        speaker_hint="female_vlogger",
        topic="daily_vlog",
    ),
    YouTubeClipSpec(
        sample_id="ja_yt_02",
        lang="ja",
        video_id="PweksFQGzmI",
        start_s=304.680,
        end_s=311.147,
        pad_before_s=0.15,
        pad_after_s=0.15,
        reference_text="続いては、日本の朝の定番、鮭を焼きます。",
        reference_zh="接下来要煎日本早餐的经典菜色——三文鱼。",
        speaker_hint="female_vlogger",
        topic="cooking_vlog",
    ),
    YouTubeClipSpec(
        sample_id="ja_yt_03",
        lang="ja",
        video_id="SmxSCZzV7j0",
        start_s=52.380,
        end_s=57.440,
        pad_before_s=0.05,
        pad_after_s=0.05,
        reference_text="早く自然な英語を話せるようになりたい！",
        reference_zh="真希望能快点说出自然的英语！",
        speaker_hint="podcast_speaker",
        topic="language_podcast",
    ),
    # Korean (Restaurant conversation & market vlog)
    YouTubeClipSpec(
        sample_id="ko_yt_01",
        lang="ko",
        video_id="2CXwo_O7xCg",
        start_s=72.326,
        end_s=76.078,
        pad_before_s=0.15,
        pad_after_s=0.15,
        reference_text="네, 더 필요하신 건 없나요?",
        reference_zh="好的，还需要点别的吗？",
        speaker_hint="dialogue_staff",
        topic="restaurant_dialogue",
    ),
    YouTubeClipSpec(
        sample_id="ko_yt_02",
        lang="ko",
        video_id="2CXwo_O7xCg",
        start_s=243.082,
        end_s=246.605,
        pad_before_s=0.15,
        pad_after_s=0.15,
        reference_text="안녕하세요, 몇 분이세요?",
        reference_zh="您好，请问几位？",
        speaker_hint="dialogue_staff",
        topic="restaurant_dialogue",
    ),
    YouTubeClipSpec(
        sample_id="ko_yt_03",
        lang="ko",
        video_id="Gy_nMwa51nY",
        start_s=366.994,
        end_s=372.660,
        pad_before_s=0.15,
        pad_after_s=0.15,
        reference_text="엄마가 매일 아침에 견과류를 먹어요.",
        reference_zh="妈妈每天早上都会吃坚果。",
        speaker_hint="female_speaker",
        topic="market_shopping",
    ),
    # Indonesian (TEDxJakarta talks)
    YouTubeClipSpec(
        sample_id="id_yt_01",
        lang="id",
        video_id="1qJH_0rsMgo",
        start_s=46.276,
        end_s=50.996,
        pad_before_s=0.15,
        pad_after_s=0.15,
        reference_text="Dia bilang dia gak bisa nanam sekarang karena dia gak bisa punya air.",
        reference_zh="他说他现在没法种地，因为他没有水。",
        speaker_hint="female_speaker",
        topic="food_security_talk",
    ),
    YouTubeClipSpec(
        sample_id="id_yt_02",
        lang="id",
        video_id="1qJH_0rsMgo",
        start_s=378.756,
        end_s=383.036,
        pad_before_s=0.15,
        pad_after_s=0.15,
        reference_text="Dan sampah makanan itu problem kita yang paling besar juga hari ini.",
        reference_zh="而食物浪费也是我们今天面临的最大问题之一。",
        speaker_hint="female_speaker",
        topic="food_security_talk",
    ),
    YouTubeClipSpec(
        sample_id="id_yt_03",
        lang="id",
        video_id="LBgWsBkjsXQ",
        start_s=86.170,
        end_s=90.388,
        pad_before_s=0.05,
        pad_after_s=0.05,
        reference_text="Tapi siapa yang mau menjadi guru SD di pelosok-pelosok Indonesia?",
        reference_zh="可是谁愿意去印度尼西亚偏远地区当小学老师呢？",
        speaker_hint="male_speaker",
        topic="education_talk",
    ),
    # Russian (Conversational podcast)
    YouTubeClipSpec(
        sample_id="ru_yt_01",
        lang="ru",
        video_id="m4Ye3_q2pyY",
        start_s=0.160,
        end_s=3.320,
        pad_before_s=0.10,
        pad_after_s=0.10,
        reference_text="Всем привет и добро пожаловать! Я — Наташа.",
        reference_zh="大家好，欢迎收听！我是娜塔莎。",
        speaker_hint="female_host_1",
        topic="podcast_greeting",
    ),
    YouTubeClipSpec(
        sample_id="ru_yt_02",
        lang="ru",
        video_id="m4Ye3_q2pyY",
        start_s=16.720,
        end_s=26.520,
        pad_before_s=0.10,
        pad_after_s=0.0,
        reference_text="Многие исследователи до сих пор спорят: «А есть ли вообще менталитет народа, национальный характер».",
        reference_zh="许多研究者至今仍在争论：到底存不存在所谓的民族心态或国民性格。",
        speaker_hint="female_host_2",
        topic="podcast_discussion",
    ),
    YouTubeClipSpec(
        sample_id="ru_yt_03",
        lang="ru",
        video_id="m4Ye3_q2pyY",
        start_s=607.840,
        end_s=615.520,
        pad_before_s=0.10,
        pad_after_s=0.10,
        reference_text="Ну и кроме того, надеяться на авось не значит, что ты думаешь, что мир такой радужный и хороший.",
        reference_zh="此外，抱有侥幸心理并不意味着你觉得这个世界一片美好乐观。",
        speaker_hint="female_host",
        topic="podcast_discussion",
    ),
)

# Curated natural Chinese reference translations for the 35 FLEURS samples
FLEURS_ZH_TRANSLATIONS: dict[str, str] = {
    "en_fl_01": "当你给几千英里外的人打电话时，你正在使用卫星通信。",
    "en_fl_02": "联合国还希望敲定一项基金，帮助受全球变暖影响的国家应对其冲击。",
    "en_fl_03": "随后，拉卡·辛格领唱了宗教赞歌。",
    "en_fl_04": "摩尔多瓦的主要宗教是东正教。",
    "en_fl_05": "有些节日活动还为带幼儿的家庭设有专门的露营区。",
    "th_fl_01": "当你给几千英里外的人打电话时，这意味着你正在使用卫星。",
    "th_fl_02": "意大利语的发音相当简单，因为大多数单词都是按拼写直接发音的。",
    "th_fl_03": "大多数地区都有舒适稳固的小型日本考斯特巴士提供服务。",
    "th_fl_04": "这是马尔泰利在四年内的第五届临时选举委员会。",
    "th_fl_05": "尽管汽车撞屋时屋里有三个人，但没有人受伤。",
    "vi_fl_01": "手工艺品可以被视为古董，尽管它们的年代比同类批量生产的产品要新得多。",
    "vi_fl_02": "随后，拉卡·辛格在演唱巴赞圣歌时担任领唱。",
    "vi_fl_03": "阿根廷以拥有世界上最优秀的马球队和马球运动员之一而闻名。",
    "vi_fl_04": "人工智能研究包括制造能够自动完成需要智能行为任务的机器。",
    "vi_fl_05": "起初，服饰深受东方拜占庭文化的强烈影响。",
    "ja_fl_01": "花大约30分钟漫步这个引人入胜的小村庄非常值得一试。",
    "ja_fl_02": "随后的两个小时内，又有三枚炸弹在政府办公设施附近爆炸。",
    "ja_fl_03": "汽车撞击时屋里有三个人，但没有人受伤。",
    "ja_fl_04": "阿根廷以拥有世界顶级的马球队和马球选手而闻名。",
    "ja_fl_05": "希伯来人家庭几乎都在户外生活。",
    "ko_fl_01": "由于迦南没有大片的森林，木材非常昂贵。",
    "ko_fl_02": "我觉得这太说不通了，这显然很不公平。",
    "ko_fl_03": "原定于周二被砍伐，但因法院的紧急裁决而得以幸免。",
    "ko_fl_04": "该患者曾前往发生埃博拉病毒感染的尼日利亚访问。",
    "ko_fl_05": "汽车撞进房子时里面有三个人，但他们中无一人受伤。",
    "id_fl_01": "这是马尔泰利在四年内的第五届临时选举委员会。",
    "id_fl_02": "你可以在黑暗中看到金字塔，也可以在演出开始前静静地观赏它。",
    "id_fl_03": "尽管被汽车撞击的屋里有三个人，但无一人受伤。",
    "id_fl_04": "大多数地区都有舒适又结实的小型日本考斯特巴士提供服务。",
    "id_fl_05": "东非群岛位于非洲东海岸外的印度洋中。",
    "ru_fl_01": "他说他发明了一个通过无线网络工作的门铃。",
    "ru_fl_02": "几千年前，一位名叫阿里斯塔克斯的人提出太阳系是围绕太阳运转的。",
    "ru_fl_03": "本季的首批病例是在七月份报告的。",
    "ru_fl_04": "只要你脱离了水流，游回来就不会比平时更困难。",
    "ru_fl_05": "由于相对偏远难达，“廷巴克图”成了充满异域风情的遥远之地的代名词。",
}

# Curated Chinese daily phone-call phrases with natural reference translations in all 7 languages
ZH_SOURCE_PHRASES: dict[str, list[dict[str, str]]] = {
    "en": [
        {"id": "zh_en_01", "zh": "喂，您好，请问您现在方便接电话吗？", "reference_target": "Hello, is now a good time for you to take a call?"},
        {"id": "zh_en_02", "zh": "您那边的声音有点小，能再说一遍吗？", "reference_target": "Your voice is a bit quiet on my end, could you say that again?"},
        {"id": "zh_en_03", "zh": "我们约明天上午十点在办公室见面可以吗？", "reference_target": "Can we meet at the office tomorrow morning at ten?"},
        {"id": "zh_en_04", "zh": "请问这个订单的总价是多少，什么时候能送到？", "reference_target": "What is the total price for this order, and when can it be delivered?"},
        {"id": "zh_en_05", "zh": "好的，我已经记下来了，稍后把地址发给您。", "reference_target": "Okay, I've noted it down and will send you the address shortly."},
        {"id": "zh_en_06", "zh": "麻烦您确认一下收货人姓名和联系电话。", "reference_target": "Could you please confirm the recipient's name and contact number?"},
    ],
    "th": [
        {"id": "zh_th_01", "zh": "喂，您好，请问您现在方便接电话吗？", "reference_target": "สวัสดีครับ/ค่ะ ตอนนี้สะดวกรับสายไหมครับ/คะ"},
        {"id": "zh_th_02", "zh": "您那边的声音有点小，能再说一遍吗？", "reference_target": "เสียงทางคุณเบาไปหน่อย ช่วยพูดอีกครั้งได้ไหมครับ/คะ"},
        {"id": "zh_th_03", "zh": "我们约明天上午十点在办公室见面可以吗？", "reference_target": "เรานัดเจอกันที่ออฟฟิศพรุ่งนี้สิบโมงเช้าได้ไหมครับ/คะ"},
        {"id": "zh_th_04", "zh": "请问这个订单的总价是多少，什么时候能送到？", "reference_target": "ขอโทษนะครับ ออเดอร์นี้ราคารวมเท่าไหร่ และจะส่งถึงเมื่อไหร่ครับ"},
        {"id": "zh_th_05", "zh": "好的，我已经记下来了，稍后把地址发给您。", "reference_target": "ได้เลยครับ จดไว้เรียบร้อยแล้ว เดี๋ยวจะส่งที่อยู่ไปให้นะครับ"},
        {"id": "zh_th_06", "zh": "麻烦您确认一下收货人姓名和联系电话。", "reference_target": "รบกวนช่วยยืนยันชื่อผู้รับและเบอร์โทรศัพท์ติดต่อด้วยนะครับ"},
    ],
    "vi": [
        {"id": "zh_vi_01", "zh": "喂，您好，请问您现在方便接电话吗？", "reference_target": "Alo, xin chào, bây giờ bạn có tiện nghe điện thoại không?"},
        {"id": "zh_vi_02", "zh": "您那边的声音有点小，能再说一遍吗？", "reference_target": "Tiếng bên bạn hơi nhỏ một chút, bạn nói lại được không?"},
        {"id": "zh_vi_03", "zh": "我们约明天上午十点在办公室见面可以吗？", "reference_target": "Chúng ta hẹn gặp nhau lúc mười giờ sáng mai ở văn phòng được không?"},
        {"id": "zh_vi_04", "zh": "请问这个订单的总价是多少，什么时候能送到？", "reference_target": "Cho hỏi tổng giá đơn hàng này là bao nhiêu và khi nào giao tới ạ?"},
        {"id": "zh_vi_05", "zh": "好的，我已经记下来了，稍后把地址发给您。", "reference_target": "Vâng, tôi đã ghi lại rồi, lát nữa tôi sẽ gửi địa chỉ cho bạn."},
        {"id": "zh_vi_06", "zh": "麻烦您确认一下收货人姓名和联系电话。", "reference_target": "Phiền bạn xác nhận lại tên người nhận và số điện thoại liên hệ nhé."},
    ],
    "ja": [
        {"id": "zh_ja_01", "zh": "喂，您好，请问您现在方便接电话吗？", "reference_target": "もしもし、こんにちは。今お電話よろしいでしょうか？"},
        {"id": "zh_ja_02", "zh": "您那边的声音有点小，能再说一遍吗？", "reference_target": "そちらの声が少し小さいのですが、もう一度言っていただけますか？"},
        {"id": "zh_ja_03", "zh": "我们约明天上午十点在办公室见面可以吗？", "reference_target": "明日の午前十時にオフィスでお会いできますか？"},
        {"id": "zh_ja_04", "zh": "请问这个订单的总价是多少，什么时候能送到？", "reference_target": "この注文の合計金額はいくらで、いつ届きますか？"},
        {"id": "zh_ja_05", "zh": "好的，我已经记下来了，稍后把地址发给您。", "reference_target": "はい、メモしました。後ほど住所をお送りします。"},
        {"id": "zh_ja_06", "zh": "麻烦您确认一下收货人姓名和联系电话。", "reference_target": "受取人のお名前とご連絡先の電話番号をご確認いただけますか。"},
    ],
    "ko": [
        {"id": "zh_ko_01", "zh": "喂，您好，请问您现在方便接电话吗？", "reference_target": "여보세요, 안녕하세요. 지금 통화 가능하신가요?"},
        {"id": "zh_ko_02", "zh": "您那边的声音有点小，能再说一遍吗？", "reference_target": "그쪽 목소리가 조금 작게 들리는데 다시 한 번 말씀해 주시겠어요?"},
        {"id": "zh_ko_03", "zh": "我们约明天上午十点在办公室见面可以吗？", "reference_target": "내일 오전 열 시에 사무실에서 만날 수 있을까요?"},
        {"id": "zh_ko_04", "zh": "请问这个订单的总价是多少，什么时候能送到？", "reference_target": "이 주문의 총 금액이 얼마이고 언제 배송되나요?"},
        {"id": "zh_ko_05", "zh": "好的，我已经记下来了，稍后把地址发给您。", "reference_target": "네, 적어 두었습니다. 잠시 후에 주소를 보내 드리겠습니다."},
        {"id": "zh_ko_06", "zh": "麻烦您确认一下收货人姓名和联系电话。", "reference_target": "수령인 성함과 연락처를 확인해 주시겠어요?"},
    ],
    "id": [
        {"id": "zh_id_01", "zh": "喂，您好，请问您现在方便接电话吗？", "reference_target": "Halo, permisi, apakah sekarang Anda bisa menerima telepon?"},
        {"id": "zh_id_02", "zh": "您那边的声音有点小，能再说一遍吗？", "reference_target": "Suara di sana agak kecil, bisakah Anda mengulanginya lagi?"},
        {"id": "zh_id_03", "zh": "我们约明天上午十点在办公室见面可以吗？", "reference_target": "Bisakah kita bertemu besok pagi jam sepuluh di kantor?"},
        {"id": "zh_id_04", "zh": "请问这个订单的总价是多少，什么时候能送到？", "reference_target": "Berapa total harga pesanan ini dan kapan bisa dikirim?"},
        {"id": "zh_id_05", "zh": "好的，我已经记下来了，稍后把地址发给您。", "reference_target": "Baik, sudah saya catat, nanti saya kirimkan alamatnya kepada Anda."},
        {"id": "zh_id_06", "zh": "麻烦您确认一下收货人姓名和联系电话。", "reference_target": "Tolong konfirmasi nama penerima dan nomor telepon yang bisa dihubungi."},
    ],
    "ru": [
        {"id": "zh_ru_01", "zh": "喂，您好，请问您现在方便接电话吗？", "reference_target": "Алло, здравствуйте, вам удобно сейчас разговаривать?"},
        {"id": "zh_ru_02", "zh": "您那边的声音有点小，能再说一遍吗？", "reference_target": "Вас немного тихо слышно, не могли бы вы повторить?"},
        {"id": "zh_ru_03", "zh": "我们约明天上午十点在办公室见面可以吗？", "reference_target": "Давайте встретимся завтра в десять утра в офисе, хорошо?"},
        {"id": "zh_ru_04", "zh": "请问这个订单的总价是多少，什么时候能送到？", "reference_target": "Подскажите, какая общая стоимость этого заказа и когда его доставят?"},
        {"id": "zh_ru_05", "zh": "好的，我已经记下来了，稍后把地址发给您。", "reference_target": "Хорошо, я всё записал, чуть позже отправлю вам адрес."},
        {"id": "zh_ru_06", "zh": "麻烦您确认一下收货人姓名和联系电话。", "reference_target": "Пожалуйста, подтвердите имя получателя и контактный телефон."},
    ],
}


def _find_silero_onnx() -> Path:
    cands = [
        REPO_ROOT / "assets" / "silero_vad.onnx",
    ]
    import importlib.util
    spec = importlib.util.find_spec("silero_vad")
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            cands.append(Path(loc) / "data" / "silero_vad.onnx")
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError("silero_vad.onnx not found")


def _compute_vad_speech_ratio(wav_path: Path) -> float:
    """Measure speech activity fraction using pure onnxruntime Silero VAD."""
    import onnxruntime as ort

    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000 or len(data) < 512:
        return 0.0

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(_find_silero_onnx()), providers=["CPUExecutionProvider"], sess_options=opts)

    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, 64), dtype=np.float32)
    sr_arr = np.array(16000, dtype=np.int64)
    probs: list[float] = []
    for off in range(0, len(data) - 511, 512):
        chunk = data[off : off + 512][np.newaxis, :]
        x_ctx = np.concatenate((context, chunk), axis=1)
        out, state = sess.run(None, {"input": x_ctx, "state": state, "sr": sr_arr})
        probs.append(float(np.asarray(out).reshape(-1)[0]))
        context = x_ctx[:, -64:].copy()
    if not probs:
        return 0.0
    speech_frames = sum(1 for p in probs if p >= 0.35)
    return round(speech_frames / len(probs), 3)


def inspect_wav(wav_path: Path) -> dict[str, Any]:
    """Inspect WAV format, duration, RMS, peak, and Silero VAD speech ratio."""
    info = sf.info(str(wav_path))
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    dur_s = len(data) / float(sr)
    rms = float(np.sqrt(np.mean(np.square(data)))) if len(data) else 0.0
    peak = float(np.max(np.abs(data))) if len(data) else 0.0
    speech_ratio = _compute_vad_speech_ratio(wav_path)
    return {
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "duration_s": round(dur_s, 3),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "vad_speech_ratio": speech_ratio,
    }


def _resolve_yt_dlp(dl_dir: Path, explicit_bin: str | None = None) -> str:
    if explicit_bin and Path(explicit_bin).is_file():
        return str(Path(explicit_bin))
    sys_bin = shutil.which("yt-dlp")
    if sys_bin:
        try:
            ver = subprocess.check_output([sys_bin, "--version"], text=True, timeout=10).strip()
            if ver >= "2026.10.01":
                return sys_bin
        except Exception:
            pass
    local_bin = dl_dir / "yt-dlp.exe"
    if not local_bin.is_file():
        url = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe"
        print(f"Downloading up-to-date yt-dlp to {local_bin}...", flush=True)
        urllib.request.urlretrieve(url, str(local_bin))
    return str(local_bin)


def _download_youtube_audio(video_id: str, dl_dir: Path, yt_dlp_bin: str) -> Path:
    existing = list(dl_dir.glob(f"yt_{video_id}.*"))
    if existing:
        return existing[0]
    out_tmpl = str(dl_dir / f"yt_{video_id}.%(ext)s")
    cmd = [
        yt_dlp_bin,
        "--no-update",
    ]
    if shutil.which("node"):
        cmd.extend(["--js-runtimes", "node"])
    cmd.extend([
        "-f",
        "bestaudio/best",
        "-o",
        out_tmpl,
        f"https://www.youtube.com/watch?v={video_id}",
    ])
    subprocess.run(cmd, check=True)
    files = list(dl_dir.glob(f"yt_{video_id}.*"))
    if not files:
        raise FileNotFoundError(f"Failed to download audio for YouTube video {video_id}")
    return files[0]


def _slice_to_16k_mono_wav(src_audio: Path, dst_wav: Path, start_s: float, end_s: float) -> None:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-to",
        f"{end_s:.3f}",
        "-i",
        str(src_audio),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True)


def _convert_to_16k_mono_wav(src_audio: Path, dst_wav: Path, normalize_quiet: bool = True) -> None:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src_audio),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True)
    if normalize_quiet:
        arr, sr = sf.read(str(dst_wav), dtype="float32", always_2d=False)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        rms = float(np.sqrt(np.mean(np.square(arr)))) if len(arr) else 0.0
        peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
        if 0.0002 < rms < 0.03 and peak > 0.0:
            gain = min(0.06 / rms, 0.90 / peak)
            if gain > 1.05:
                arr = np.clip(arr * gain, -0.95, 0.95).astype(np.float32)
                sf.write(str(dst_wav), arr, int(sr), subtype="PCM_16")


def collect_youtube_samples(lang: str, dl_dir: Path, yt_dlp_bin: str, force: bool = False) -> list[dict[str, Any]]:
    clips = [c for c in YOUTUBE_CLIPS if c.lang == lang]
    entries: list[dict[str, Any]] = []
    for clip in clips:
        out_wav = EVAL_DIR / lang / f"{clip.sample_id}.wav"
        if force or not out_wav.is_file():
            src_audio = _download_youtube_audio(clip.video_id, dl_dir, yt_dlp_bin)
            s0 = max(0.0, clip.start_s - clip.pad_before_s)
            e0 = clip.end_s + clip.pad_after_s
            _slice_to_16k_mono_wav(src_audio, out_wav, s0, e0)
        stats = inspect_wav(out_wav)
        entries.append(
            {
                "id": clip.sample_id,
                "lang": lang,
                "audio_path": out_wav.relative_to(REPO_ROOT).as_posix(),
                "duration_s": stats["duration_s"],
                "sample_rate": stats["sample_rate"],
                "channels": stats["channels"],
                "rms": stats["rms"],
                "peak": stats["peak"],
                "vad_speech_ratio": stats["vad_speech_ratio"],
                "source_type": "youtube_spoken",
                "source_url": f"https://www.youtube.com/watch?v={clip.video_id}&t={int(clip.start_s)}s",
                "speaker_info": clip.speaker_hint,
                "topic": clip.topic,
                "reference_text": clip.reference_text,
                "reference_zh": clip.reference_zh,
            }
        )
    return entries


def collect_fleurs_samples(
    lang: str,
    dl_dir: Path,
    target_count: int = 5,
    force: bool = False,
) -> list[dict[str, Any]]:
    fleurs_code = FLEURS_LANG_MAP[lang]
    tsv_url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{fleurs_code}/dev.tsv"
    tar_url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{fleurs_code}/audio/dev.tar.gz"
    source_page = f"https://huggingface.co/datasets/google/fleurs/tree/main/data/{fleurs_code}"

    # Check if already extracted on disk and not force
    existing_json = EVAL_DIR / lang / "_fleurs_meta.json"
    if not force and existing_json.is_file():
        cached = json.loads(existing_json.read_text(encoding="utf-8"))
        if len(cached) >= target_count and all((REPO_ROOT / item["audio_path"]).is_file() for item in cached):
            for item in cached:
                item.update(inspect_wav(REPO_ROOT / item["audio_path"]))
                if item["id"] in FLEURS_ZH_TRANSLATIONS:
                    item["reference_zh"] = FLEURS_ZH_TRANSLATIONS[item["id"]]
            return cached[:target_count]

    req_tsv = urllib.request.Request(tsv_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req_tsv, timeout=30) as r:
        tsv_lines = r.read().decode("utf-8").splitlines()

    by_fname: dict[str, dict[str, Any]] = {}
    for line in tsv_lines:
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) < 7:
            continue
        utt_id, fname, raw_text, _norm_text, _chars, num_samples, gender = parts[:7]
        try:
            dur_s = int(num_samples) / 16000.0
        except ValueError:
            continue
        if 2.8 <= dur_s <= 9.5:
            by_fname[fname] = {
                "utt_id": utt_id,
                "fname": fname,
                "raw_text": raw_text.strip().strip('"'),
                "gender": gender.strip().upper(),
                "est_dur_s": round(dur_s, 2),
            }

    # Check which genders exist in this FLEURS dev split
    avail_male = sum(1 for m in by_fname.values() if m["gender"] == "MALE")
    avail_female = sum(1 for m in by_fname.values() if m["gender"] == "FEMALE")
    if avail_male >= 5 and avail_female >= 5:
        need_male = target_count // 2 + (target_count % 2)
        need_female = target_count - need_male
    elif avail_male >= target_count:
        need_male = target_count
        need_female = 0
    else:
        need_male = 0
        need_female = target_count

    picked: list[dict[str, Any]] = []
    male_cnt = 0
    female_cnt = 0
    seen_utt_ids: set[str] = set()
    scanned = 0

    req_tar = urllib.request.Request(tar_url, headers={"User-Agent": "Mozilla/5.0"})
    resp = urllib.request.urlopen(req_tar, timeout=60)
    try:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".wav"):
                    continue
                scanned += 1
                fname = Path(member.name).name
                meta = by_fname.get(fname)
                if meta is None or meta["utt_id"] in seen_utt_ids:
                    continue
                gender = meta["gender"]
                # Relax gender quota after scanning 60 files so we don't stream an entire 250MB tarball
                if scanned <= 60:
                    if gender == "MALE" and male_cnt >= need_male:
                        continue
                    if gender == "FEMALE" and female_cnt >= need_female:
                        continue
                if gender not in ("MALE", "FEMALE"):
                    continue

                raw_f = tf.extractfile(member)
                if raw_f is None:
                    continue
                tmp_raw = dl_dir / f"{lang}_{fname}"
                tmp_raw.write_bytes(raw_f.read())

                idx = len(picked) + 1
                sample_id = f"{lang}_fl_{idx:02d}"
                out_wav = EVAL_DIR / lang / f"{sample_id}.wav"
                _convert_to_16k_mono_wav(tmp_raw, out_wav)
                tmp_raw.unlink(missing_ok=True)

                stats = inspect_wav(out_wav)
                if stats["rms"] <= 0.005 or not (1.5 <= stats["duration_s"] <= 15.0):
                    out_wav.unlink(missing_ok=True)
                    continue

                seen_utt_ids.add(meta["utt_id"])
                entry = {
                    "id": sample_id,
                    "lang": lang,
                    "audio_path": out_wav.relative_to(REPO_ROOT).as_posix(),
                    "duration_s": stats["duration_s"],
                    "sample_rate": stats["sample_rate"],
                    "channels": stats["channels"],
                    "rms": stats["rms"],
                    "peak": stats["peak"],
                    "vad_speech_ratio": stats["vad_speech_ratio"],
                    "source_type": "fleurs_real_speech",
                    "source_url": source_page,
                    "fleurs_utt_id": meta["utt_id"],
                    "fleurs_filename": fname,
                    "speaker_info": gender.lower(),
                    "reference_text": meta["raw_text"],
                    "reference_zh": FLEURS_ZH_TRANSLATIONS.get(sample_id, ""),
                }
                picked.append(entry)
                if gender == "MALE":
                    male_cnt += 1
                else:
                    female_cnt += 1

                if len(picked) >= target_count:
                    break
    finally:
        resp.close()

    final = picked

    existing_json.parent.mkdir(parents=True, exist_ok=True)
    existing_json.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    return final


def validate_samples(samples: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    for s in samples:
        wav_path = REPO_ROOT / s["audio_path"]
        if not wav_path.is_file():
            issues.append(f"{s['id']}: missing wav {wav_path}")
            continue
        if s["sample_rate"] != 16000:
            issues.append(f"{s['id']}: sample_rate={s['sample_rate']} != 16000")
        if s["channels"] != 1:
            issues.append(f"{s['id']}: channels={s['channels']} != 1")
        if not (1.5 <= s["duration_s"] <= 15.0):
            issues.append(f"{s['id']}: duration_s={s['duration_s']} out of [1.5, 15.0]")
        if s["rms"] <= 0.005:
            issues.append(f"{s['id']}: rms={s['rms']} <= 0.005")
        if s["vad_speech_ratio"] < 0.20:
            issues.append(f"{s['id']}: low vad_speech_ratio={s['vad_speech_ratio']}")
        if not s["reference_text"].strip():
            issues.append(f"{s['id']}: empty reference_text")
        if not s["reference_zh"].strip():
            issues.append(f"{s['id']}: empty reference_zh")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare 7-language real spoken evaluation dataset")
    parser.add_argument("--langs", nargs="+", default=list(TARGET_LANGS), choices=list(TARGET_LANGS))
    parser.add_argument("--yt-dlp", default=None, help="Optional path to yt-dlp binary")
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract audio")
    parser.add_argument("--keep-tmp", action="store_true", help="Keep .tmp_dl after completion")
    args = parser.parse_args()

    # Ensure zero external HF cache pollution
    TMP_DL_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(TMP_DL_DIR / "hf")
    os.environ["HF_HUB_CACHE"] = str(TMP_DL_DIR / "hf" / "hub")
    yt_dlp_bin = _resolve_yt_dlp(TMP_DL_DIR, args.yt_dlp)

    all_samples: list[dict[str, Any]] = []
    for lang in args.langs:
        print(f"\n=== Collecting language: {lang} ===", flush=True)
        yt_entries = collect_youtube_samples(lang, TMP_DL_DIR, yt_dlp_bin, force=args.force)
        fl_entries = collect_fleurs_samples(lang, TMP_DL_DIR, target_count=5, force=args.force)
        lang_entries = yt_entries + fl_entries
        for item in lang_entries:
            print(
                f"  {item['id']:10s} | {item['source_type']:18s} | {item['duration_s']:5.2f}s | "
                f"rms={item['rms']:.4f} | vad={item['vad_speech_ratio']:.2f} | {item['reference_text'][:60]}",
                flush=True,
            )
        all_samples.extend(lang_entries)

    issues = validate_samples(all_samples)
    manifest = {
        "dataset": "CallTranslator_Multilang_Real_Eval_v1",
        "languages": list(args.langs),
        "total_samples": len(all_samples),
        "counts_by_lang": {l: sum(1 for s in all_samples if s["lang"] == l) for l in args.langs},
        "samples": all_samples,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    zh_payload = {
        "dataset": "CallTranslator_Zh_Source_Phrases_v1",
        "languages": list(args.langs),
        "phrases_by_lang": {l: ZH_SOURCE_PHRASES[l] for l in args.langs},
    }
    ZH_PHRASES_PATH.write_text(json.dumps(zh_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.keep_tmp and TMP_DL_DIR.exists():
        shutil.rmtree(TMP_DL_DIR, ignore_errors=True)

    print(f"\nWrote manifest: {MANIFEST_PATH} ({len(all_samples)} samples)")
    print(f"Wrote zh phrases: {ZH_PHRASES_PATH}")
    if issues:
        print("VALIDATION WARNINGS:")
        for iss in issues:
            print("  -", iss)
        return 1
    print("All audio & metadata checks PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
