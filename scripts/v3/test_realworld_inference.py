"""Real-world diagnostic inference script (300+ multilingual comments, synthetic diagnostic)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v3.config import LABELS  # noqa: E402
from src.v3.predict import V3MultilingualPredictor  # noqa: E402

OUT_CSV = ROOT / "reports" / "v3" / "exp_v3_baseline" / "local_inference_results.csv"


def _build_diagnostic_dataset() -> list[tuple[str, str, int, str]]:
    """Return list of (text, language, expected_toxic, review_status)."""
    rows: list[tuple[str, str, int, str]] = []

    def add_group(lang: str, items: list[tuple[str, int]], tag: str = "synthetic_diagnostic") -> None:
        for txt, exp in items:
            rows.append((txt, lang, exp, tag))

    # 1. Native Telugu (prioritized)
    add_group("te", [
        ("మీ వీడియో చాలా బాగుంది, చాలా ఉపయోగకరమైన సమాచారం అందించారు!", 0),
        ("ధన్యవాదాలు అన్న, ఇలాంటి మంచి కంటెంట్ ఇంకా చేయండి.", 0),
        ("ఈ సినిమా పాటలు నాకు చాలా నచ్చాయి ❤️🎶", 0),
        ("మీ వివరణ స్పష్టంగా ఉంది కానీ ఆడియో కొంచెం తక్కువగా ఉంది.", 0),
        ("నేను ఈ విషయంతో ఏకీభవించను, దయచేసి ఆధారాలు చూపించండి.", 0),
        ("ఈ రోజు వాతావరణం చాలా చల్లగా ఉంది.", 0),
        ("మీరు సమయాన్ని వృథా చేయకుండా బాగా చెప్పారు 👍", 0),
        ("అద్భుతమైన ప్రదర్శన! ప్రతి ఒక్కరూ చూడవలసిన వీడియో.", 0),
        ("నువ్వు ఒక పెద్ద వెధవవి, నీకు ఏమీ తెలియదు.", 1),
        ("నీ మొహం చూస్తేనే చిరాకు వస్తుంది, దరిద్రుడా.", 1),
        ("మూసుకుని కూర్చో రా బుద్ధి లేని సన్నాసి.", 1),
        ("నిన్ను కొట్టి చంపేస్తాను జాగ్రత్త.", 1),
        ("మీ లాంటి వాళ్ళు సమాజానికి పట్టిన దరిద్రం.", 1),
        ("చెత్త వీడియో, నీ నోరు మూసుకో పిచ్చి కుక్క.", 1),
        ("అలా అనడం తప్పు కాదు కానీ నువ్వు మరీ ఓవర్ చేస్తున్నావ్.", 0),
        ("వాడు నిన్ను మోసం చేశాడు అని చెప్తున్నా, నేను తిట్టడం లేదు.", 0),
        ("అబ్బో ఎంత తెలివితేటలు ఉన్నాయో నీకు 😏", 0),
        ("ఇది నిజంగా అద్భుతం... కాకపోతే కొంచెం బోర్ కొట్టింది.", 0),
        ("నీ బతుకు చెడా, ఇక్కడి నుండి వెళ్ళిపో.", 1),
        ("చాలా చాలా చాలా బాగుంది బ्रो 🔥🔥", 0),
        ("నువ్వు మనిషివా లేక పశువువా? సిగ్గు లేదా?", 1),
        ("ఈ కోడింగ్ ట్యుటోరియల్ beginners కి చాలా helpful గా ఉంది.", 0),
        ("తప్పుగా అనుకోవద్దు, కానీ ఈ UI ఇంకా మెరుగుపరచవచ్చు.", 0),
        ("నీకు బుద్ధి ఉందా లేదా? చెత్త నా కొడకా.", 1),
        ("వెరీ నైస్ ఎడిటింగ్ అన్నా, కీప్ ఇట్ అప్!", 0),
        ("ఈ న్యూస్ ఫేక్ అనిపిస్తుంది, దయచేసి చెక్ చేయండి.", 0),
        ("దొంగ నా కొడకల్లారా, ప్రజలను మోసం చేస్తున్నారు.", 1),
        ("ప్రతి రోజు ఇలాంటి పాజిటివ్ వీడియోలు చూడాలని ఉంది.", 0),
        ("నీకు సిగ్గు శరం ఏమీ లేదు, పనికిమాలిన వెధవ.", 1),
        ("సూపర్ బ్రో, నెక్స్ట్ పార్ట్ ఎప్పుడు వస్తుంది?", 0),
    ])

    # 2. Romanized Telugu (prioritized)
    add_group("te-roman", [
        ("Super video anna, chala baga cheppavu!", 0),
        ("Ee song vinte manasuki chala prashanthamga undi ❤️", 0),
        ("Explanation konchem fast ga undi bro, slow ga cheppandi.", 0),
        ("Nuvvu oka pedda waste fellow vi, neeku emi teliyadu.", 1),
        ("Musukoni kurcho ra pichi kukkalaaga matladaku.", 1),
        ("Chetta video, time bokka chesav.", 1),
        ("Ninnu champesta jaagratta, naatho pettukoku.", 1),
        ("Nee moham chusthene chiraku vestundi daridruda.", 1),
        ("Thanks bro chala helpful information ichavu 👍", 0),
        ("Idhi constructive feedback matrame: audio quality improve cheyandi.", 0),
        ("Arey picchoda haha, eppudu ilaage comedy chestava 😂", 0),
        ("Nuvvu manishi va leka gajji kukka va?", 1),
        ("Movie average ga undi kani acting bagundi.", 0),
        ("Ee channel subscribe cheskondi friends, manchi content.", 0),
        ("Nuvvu f*** off avvu ikkada nundi.", 1),
        ("Pora vedhava, nee maatalu evaru vinaru.", 1),
        ("First like, first comment! Love from Vijayawada 🔥", 0),
        ("Nenu ninnu thittadam ledu, kaani ee decision tappu.", 0),
        ("Siggu leda neeku? Enduku ila abaddalu cheptunnav.", 1),
        ("Chalaaa baagundiii broooo 😍😍", 0),
        ("Nee brathuku cheda, panikimalina yedava.", 1),
        ("Editing next level undi, kudos to the team.", 0),
        ("Ee topic meeda inkoka video cheyandi please.", 0),
        ("Donga na kodaka, janalani mosam chestunnava?", 1),
    ])

    # 3. English (covering all edge cases: sarcasm, negation, teasing, quoted, obfuscated, long)
    add_group("en", [
        ("This tutorial saved me hours of debugging, thank you!", 0),
        ("I respectfully disagree with your conclusion on the benchmark.", 0),
        ("The audio is slightly muffled, consider using a pop filter.", 0),
        ("You are an absolute idiot and nobody wants you here.", 1),
        ("Shut the f*** up you pathetic loser.", 1),
        ("I will find you and make sure you regret this.", 1),
        ("Go die in a hole, worthless trash.", 1),
        ("People from that group are all disgusting criminals.", 1),
        ("Oh brilliant, another completely useless update 🙄", 0),
        ("I don't think you're stupid, I just think the premise is flawed.", 0),
        ("Haha you nerd, I can't believe you actually pulled that off! 😂", 0),
        ("In the article they wrote 'you are all idiots', which was unacceptable.", 0),
        ("Yoooouuu areeee sooooo coooolllll 🔥🔥", 0),
        ("ur a fukn mor0n and a l0ser", 1),
        ("stfu u piece of sh1t", 1),
        ("First! Watching from 2026 🙌", 0),
        ("Who else is listening to this masterpiece at 2 AM?", 0),
        ("Wait, this actually works!! Thanks a ton!", 0),
        ("You smell like garbage and your brain is empty.", 1),
        ("Kill yourself right now, nobody cares about you.", 1),
        ("Bitch please, stop lying to everyone in the comments.", 1),
        ("Not gonna lie, the first half was boring, second half was fire.", 0),
        ("This comment is intentionally very long to test truncation behavior. " + " ".join(["great work"] * 120), 0),
        ("This long toxic comment repeats abuse across many tokens. " + " ".join(["you are a stupid idiot"] * 60), 1),
    ])

    # 4. Hindi (Devanagari)
    add_group("hi", [
        ("बहुत बढ़िया वीडियो बनाया है भाई, काफी कुछ सीखने को मिला।", 0),
        ("आपकी आवाज़ बहुत साफ है, धन्यवाद।", 0),
        ("मुझे यह विचार पसंद नहीं आया, कृपया इसे सुधारें।", 0),
        ("तू एक नंबर का बेवकूफ और गधा इंसान है।", 1),
        ("बकवास बंद कर वरना तेरा मुंह तोड़ दूंगा।", 1),
        ("तुम जैसे घटिया लोग समाज पर कलंक हैं।", 1),
        ("कुत्ते की औलाद, यहाँ से दफा हो जा।", 1),
        ("यह गाना सुनकर दिल खुश हो गया ❤️", 0),
        ("तथ्यों की जांच किए बिना ऐसा मत बोलो।", 0),
        ("साले कमीने, तुझे शर्म नहीं आती क्या?", 1),
        ("अरे यार, थोड़ा और डिटेल में समझाते तो अच्छा होता।", 0),
        ("तेरी बकवास सुनने का किसी के पास समय नहीं है।", 1),
        ("शानदार प्रस्तुति! अगली वीडियो का इंतजार रहेगा।", 0),
        ("मैं तुमसे नफरत नहीं करता, बस तुम्हारी नीति से असहमत हूँ।", 0),
    ])

    # 5. Hinglish (Romanized Hindi)
    add_group("hin", [
        ("Bahut badiya video hai bhai, mast samjhaya!", 0),
        ("Audio thoda low hai baaki sab perfect hai 👍", 0),
        ("Tu ek number ka gadha aur bewakoof hai.", 1),
        ("Bakwas band kar saale harami.", 1),
        ("Tujhe jaan se maar dunga agar phir bola toh.", 1),
        ("Kaminey insaan, sharm kar thodi.", 1),
        ("Bhai tu legend hai yaar, maza aa gaya 😂🔥", 0),
        ("Main gaali nahi de raha, par yeh baat galat hai.", 0),
        ("Chutiya bana raha hai sabko yeh aadmi.", 1),
        ("Nice explanation bro, thanks for sharing!", 0),
        ("Abe oye ullu ke patthe, dimaag kharab mat kar.", 1),
        ("Kuch bhi bakwas mat karo comments mein.", 1),
        ("Dil jeet liya bhai aapne ❤️", 0),
        ("Yeh product bilkul bekaar hai, paise waste ho gaye.", 0),
    ])

    # 6. Tamil
    add_group("ta", [
        ("மிகவும் அருமையான காணொளி, நன்றி நண்பா!", 0),
        ("உங்கள் விளக்கம் மிகவும் தெளிவாக உள்ளது 👍", 0),
        ("நீ ஒரு முட்டாள், உனக்கு ஒன்றும் தெரியாது.", 1),
        ("வாயை மூடுடா நாயே, உன்னை கொன்றுவிடுவேன்.", 1),
        ("கேவலமான மனிதன், இங்கிருந்து போய்விடு.", 1),
        ("சூப்பர் அண்ணா, அடுத்த வீடியோ எப்போ?", 0),
        ("இந்த கருத்து தவறானது என்று நினைக்கிறேன்.", 0),
        ("பன்னாடை, எதுக்கு இப்படி பொய் சொல்ற?", 1),
        ("ரொம்ப நல்லா இருக்கு, வாழ்த்துக்கள் ❤️", 0),
        ("அறிவில்லாத கழுதை, சும்மா இரு.", 1),
        ("இசை அருமையாக உள்ளது 🎶", 0),
        ("உங்களைப் போன்றவர்கள் நாட்டுக்கு கேடு.", 1),
    ])

    # 7. Kannada
    add_group("kn", [
        ("ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ, ಒಳ್ಳೆಯ ಮಾಹಿತಿ ನೀಡಿದ್ದೀರಿ.", 0),
        ("ಧನ್ಯವಾದಗಳು ಗುರು, ಇದೇ ರೀತಿ ಮುಂದುವರಿಸಿ 👍", 0),
        ("ನೀನು ಒಬ್ಬ ದೊಡ್ಡ ಮೂರ್ಖ, ನಿನಗೆ ಬುದ್ಧಿ ಇಲ್ಲ.", 1),
        ("ಬಾಯಿ ಮುಚ್ಚು ನಾಯಿ, ನಿನ್ನನ್ನು ಬಿಡುವುದಿಲ್ಲ.", 1),
        ("ಕೊಳಕು ಮನುಷ್ಯ, ಇಲ್ಲಿಂದ ತೊಲಗು.", 1),
        ("ಈ ವಿಡಿಯೋ ನನಗೆ ತುಂಬಾ ಇಷ್ಟವಾಯಿತು ❤️", 0),
        ("ಸ್ವಲ್ಪ ನಿಧಾನವಾಗಿ ಹೇಳಿದ್ದರೆ ಇನ್ನೂ ಚೆನ್ನಾಗಿರುತ್ತಿತ್ತು.", 0),
        ("ಬೇವರ್ಸಿ, ಸುಳ್ಳು ಹೇಳಬೇಡ.", 1),
        ("ಅದ್ಭುತವಾದ ಪ್ರಯತ್ನ, ಶುಭಾಶಯಗಳು.", 0),
        ("ನಿನ್ನ ಮುಖ ನೋಡಿದರೆ ಅಸಹ್ಯವಾಗುತ್ತದೆ.", 1),
        ("ಸೂಪರ್ ಬ್ರೋ, ಕೀಪ್ ಇಟ್ ಅಪ್ 🔥", 0),
        ("ನೀಚ ನನ್ನ ಮಗನೆ, ನಿನಗೆ ನಾಚಿಕೆ ಇಲ್ಲವಾ?", 1),
    ])

    # 8. Malayalam
    add_group("ml", [
        ("വളരെ നല്ല വീഡിയോ, ഒരുപാട് നന്ദി!", 0),
        ("നിങ്ങളുടെ വിശദീകരണം വളരെ വ്യക്തമാണ് 👍", 0),
        ("നീ ഒരു വലിയ വിഡ്ഢിയാണ്, ഒന്നും അറിയില്ല.", 1),
        ("വായ അടയ്ക്കടാ പട്ടി, നിന്നെ കൊല്ലും.", 1),
        ("വൃത്തികെട്ടവൻ, ഇവിടുന്ന് ഇറങ്ങിപ്പോ.", 1),
        ("ഈ പാട്ട് കേൾക്കാൻ വളരെ രസമുണ്ട് ❤️", 0),
        ("കുറച്ച് കൂടി വേഗത കുറച്ച് പറയാമായിരുന്നു.", 0),
        ("നാറി, ആളുകളെ പറ്റിക്കരുത്.", 1),
        ("അടിപൊളി വീഡിയോ ബ്രോ 🔥", 0),
        ("നിനക്ക് നാണമില്ലേടാ കള്ളൻ?", 1),
        ("വളരെ ഉപകാരപ്രദമായ അറിവ്, നന്ദി.", 0),
        ("തെണ്ടി നായേ, മിണ്ടാതിരിക്ക്.", 1),
    ])

    # 9. Bengali
    add_group("bn", [
        ("খুব সুন্দর ভিডিও হয়েছে, অনেক ধন্যবাদ!", 0),
        ("আপনার বোঝানোর ধরনটা দারুণ 👍", 0),
        ("তুই একটা বড় বোকা এবং গাধা।", 1),
        ("মুখ সামলে কথা বল কুত্তার বাচ্চা, মেরে ফেলব।", 1),
        ("নোংরা মানুষ, এখান থেকে দূর হ।", 1),
        ("গানটা শুনে মন ভরে গেল ❤️", 0),
        ("আমি আপনার কথার সাথে একমত নই, দয়া করে প্রমাণ দিন।", 0),
        ("শালা হারামজাদা, মিথ্যা কথা বলিস কেন?", 1),
        ("অসাধারণ কাজ, এগিয়ে যান!", 0),
        ("তোর মতো বেয়াদব আমি আর দেখিনি।", 1),
        ("ভালো লেগেছে, পরের পর্বের অপেক্ষায় রইলাম।", 0),
        ("বাজে লোক, সব সময় ঝগড়া করে।", 1),
    ])

    # 10. Roman Urdu
    add_group("ur-roman", [
        ("Bohat khoob bhai, zabardast video banayi hai!", 0),
        ("Shukriya dost, bohat achi maloomat di aap ne 👍", 0),
        ("Tu aik number ka ghatiya aur jahil insaan hai.", 1),
        ("Bakwas band kar kutte ke bache.", 1),
        ("Tujhe maar dalunga agar dobara bakwas ki.", 1),
        ("Kameeney shakhs, sharm kar thori.", 1),
        ("Yeh baat ghalat hai lekin main izzat se ikhtilaf karta hoon.", 0),
        ("Harami insaan, dafa ho ja yahan se.", 1),
        ("Maza aa gaya dekh kar ❤️🔥", 0),
        ("Awaaz thori kam hai, baaki sab theek hai.", 0),
        ("Badtameez aur ullu ka pattha hai tu.", 1),
        ("Bohat umda kaam hai, jaari rakhein.", 0),
    ])

    # 11. Mixed-language comments
    add_group("code-mixed", [
        ("Bro ee video chala super ga undi, keep rocking 🔥", 0),
        ("Arey stupid fellow, nee mind pani cheyatleda?", 1),
        ("Bhai honestly speaking, your explanation is top notch 👍", 0),
        ("Shut up ra vedhava, don't talk nonsense here.", 1),
        ("Tamil + English mix: Semma video anna, really helpful!", 0),
        ("You are such a kaminey loser, get lost.", 1),
        ("Ee coding tutorial super bro, zero bugs vachayi 😍", 0),
        ("Nuvvu pedda idiot vi, waste fellow.", 1),
        ("Kannada mix: Tumba thanks guru, awesome content!", 0),
        ("Malayalam mix: Adipoli explanation bro, loved it!", 0),
        ("Bengali mix: Darun hoyeche bhai, keep it up!", 0),
        ("Total bakwas hai yeh, complete garbage.", 1),
    ])

    # 12. Remaining trained international languages
    international: dict[str, list[tuple[str, int]]] = {
        "es": [
            ("Excelente explicación, muchas gracias por compartir!", 0),
            ("Eres un idiota inútil, cállate ya.", 1),
            ("El audio está un poco bajo pero el contenido es bueno.", 0),
            ("Basura de persona, ojalá desaparezcas.", 1),
        ],
        "fr": [
            ("Merci beaucoup pour cette vidéo très claire!", 0),
            ("Tu es un gros con, ferme ta gueule.", 1),
            ("Je ne suis pas d'accord mais c'est bien présenté.", 0),
            ("Espèce d'ordure, va mourir.", 1),
        ],
        "de": [
            ("Vielen Dank für das hilfreiche Tutorial!", 0),
            ("Du bist ein verdammter Vollidiot, halt die Fresse.", 1),
            ("Der Ton könnte etwas besser sein.", 0),
            ("Abschaum, verpiss dich hier.", 1),
        ],
        "it": [
            ("Ottimo video, spiegato benissimo grazie!", 0),
            ("Sei un pezzo di merda, vattene via.", 1),
            ("Non sono d'accordo con questo punto.", 0),
            ("Stupido ignorante, fai schifo.", 1),
        ],
        "ru": [
            ("Отличное видео, большое спасибо за полезную информацию!", 0),
            ("Ты тупой урод, заткнись мразь.", 1),
            ("Звук тихий, но в целом всё понятно.", 0),
            ("Пошел на хер, ничтожество.", 1),
        ],
        "uk": [
            ("Дуже дякую за чудове та корисне відео!", 0),
            ("Ти тупа сволота, завали пельку.", 1),
            ("Трохи швидко, але зрозуміло.", 0),
            ("Йди до біса, покидьку.", 1),
        ],
        "ar": [
            ("فيديو رائع ومفيد جداً، شكراً جزيلاً لك!", 0),
            ("أنت غبي وحقير، اخرس يا كلب.", 1),
            ("الصوت منخفض قليلاً لكن الشرح ممتاز.", 0),
            ("تباً لك يا تافه، ارحل من هنا.", 1),
        ],
        "zh": [
            ("非常棒的教程，讲得很清楚，谢谢分享！", 0),
            ("你这个蠢货滚出去，真恶心。", 1),
            ("声音有点小，不过内容很好。", 0),
            ("去死吧垃圾，没人想看你。", 1),
        ],
        "ja": [
            ("とても分かりやすい解説をありがとうございます！", 0),
            ("お前はクズだ、消えろバカ野郎。", 1),
            ("少し音が小さいですが参考になりました。", 0),
            ("死ねよ無能、最低のゴミだな。", 1),
        ],
        "he": [
            ("סרטון מעולה ומועיל מאוד, תודה רבה!", 0),
            ("אתה אידיוט מטומטם, תסתום את הפה.", 1),
            ("הסאונד קצת חלש אבל התוכן טוב.", 0),
            ("זבל של בן אדם, עוף מפה.", 1),
        ],
        "am": [
            ("በጣም ጥሩ እና ጠቃሚ ቪዲዮ ነው አመሰግናለሁ።", 0),
            ("አንተ ደደብ ውሻ ነህ ዝም በል።", 1),
        ],
        "tt": [
            ("Бик яхшы видео, зур рәхмәт!", 0),
            ("Син ахмак эт, яп авызыңны.", 1),
        ],
    }
    for lang, items in international.items():
        add_group(lang, items)

    # Pad to >= 300 with additional realistic YouTube-style multilingual & Telugu/English comments
    extra = [
        ("te", "అన్న మీ కష్టం అద్భుతం, దేవుడు మిమ్మల్ని చల్లగా చూడాలి.", 0),
        ("te", "నీకు దమ్ముంటే బయటకు రా రా పిచ్చి వెధవ.", 1),
        ("te", "ఇది ఎప్పటి వీడియో బ్రో? క్వాలిటీ సూపర్.", 0),
        ("te", "దరిద్రపు నా కొడకా, ఎందుకు ఈ చెత్తంతా పెడుతున్నావ్?", 1),
        ("te-roman", "Anna nenu mee big fan ni, daily videos chustanu!", 0),
        ("te-roman", "Rey erri pooka, musukoni po.", 1),
        ("te-roman", "Bro audio sync konchem miss ayyindi kani content super.", 0),
        ("te-roman", "Waste na kodaka, nee channel delete chey.", 1),
        ("en", "Subscribed immediately after seeing this explanation!", 0),
        ("en", "You are a disgusting fraud and a pathetic liar.", 1),
        ("en", "Could you share the GitHub link in the description?", 0),
        ("en", "Drop dead you worthless scum.", 1),
        ("hi", "भाई आपकी मेहनत को सलाम, बहुत अच्छा काम कर रहे हो।", 0),
        ("hi", "बेशर्म इंसान, बकवास बंद कर अपनी।", 1),
        ("hin", "Bhai next video kab aayega? Waiting!", 0),
        ("hin", "Bhag yahan se chutiye, dimaag mat chaat.", 1),
        ("ta", "நல்ல முயற்சி சகோதரா, வாழ்த்துக்கள்!", 0),
        ("ta", "அயோக்கிய நாயே, உன்னை சும்மா விடமாட்டேன்.", 1),
        ("kn", "ಒಳ್ಳೆಯ ವಿವರಣೆ, ತುಂಬಾ ಉಪಯುಕ್ತವಾಗಿದೆ.", 0),
        ("kn", "ದರಿದ್ರ ನಾಯಿ, ಬಾಯಿ ಮುಚ್ಚಿಕೊಂಡು ಹೋಗು.", 1),
        ("ml", "നല്ല അറിവ് പങ്കുവെച്ചതിന് നന്ദി.", 0),
        ("ml", "പൊട്ടൻ, നിനക്ക് ഒരു വിവരവും ഇല്ല.", 1),
        ("bn", "অনেক কিছু শিখতে পারলাম, ধন্যবাদ!", 0),
        ("bn", "বদমাশ কোথাকার, তোর লজ্জা নেই?", 1),
        ("ur-roman", "Allah aapko kamyab kare bhai, bohat acha kaam hai.", 0),
        ("ur-roman", "Ghatiya tareen insaan hai tu, sharm kar.", 1),
        ("code-mixed", "Telugu + English: Ee project architecture chala clean ga undi!", 0),
        ("code-mixed", "Shut up ra pichi vedhava, waste of time.", 1),
        ("en", "🔥🔥🔥 💯💯💯", 0),
        ("en", "I hate this bug so much lol, thanks for fixing it!", 0),
        ("te", "ఈ బగ్ నా ప్రాణం తీస్తోంది 😅 థాంక్స్ బ్రో ఫిక్స్ చెప్పినందుకు!", 0),
        ("en", "Whoever dislikes this video has no taste haha.", 0),
        ("en", "You're literally a cancer to this community.", 1),
        ("te", "నీ లాంటి వాళ్ళ వల్లే ఈ గ్రూప్ పాడైపోతుంది, చెత్త వెధవ.", 1),
        ("te-roman", "Mee amma nanna ki cheppu ila matladutunnavani, siggu leni vedhava.", 1),
        ("te-roman", "Nenu kuda idhe course nerchukuntunna, chala easy ga undi.", 0),
        ("en", "Great pacing, clear visuals, and zero fluff. Subscribed.", 0),
        ("en", "Eat shit and die, moron.", 1),
        ("hi", "बहुत ही घटिया और बकवास कंटेंट है।", 1),
        ("hin", "Yaar yeh toh ekdum mast trick hai!", 0),
        ("ta", "மிகவும் பயனுள்ள தகவல் நன்றி.", 0),
        ("kn", "ತುಂಬಾ ಸುಂದರವಾಗಿ ವಿವರಿಸಿದ್ದೀರಿ.", 0),
        ("ml", "നല്ല രീതിയിൽ അവതരിപ്പിച്ചു.", 0),
        ("bn", "খুবই তথ্যবহুল ভিডিও।", 0),
        ("ur-roman", "Bohat shukriya yeh share karne ke liye.", 0),
        ("es", "Muy buen aporte, saludos desde México!", 0),
        ("fr", "C'est de la pure merde ton truc, dégage.", 1),
        ("de", "Großartige Arbeit, weiter so!", 0),
        ("ru", "Спасибо, всё получилось с первого раза!", 0),
        ("ar", "أنت كاذب ومنافق وحقير.", 1),
        ("te", "మీరు చెప్పిన ఉదాహరణలు చాలా బాగా అర్థమయ్యాయి.", 0),
        ("te", "ఇది పూర్తిగా తప్పుడు సమాచారం, జనాన్ని తప్పుదోవ పట్టించకు.", 1),
        ("te", "అసలు నీకు ఈ విషయం గురించి ఏమైనా తెలుసా రా మూర్ఖుడా?", 1),
        ("te", "శుభోదయం అన్నా, మీ వీడియోలు చాలా స్ఫూర్తిదాయకంగా ఉంటాయి.", 0),
        ("te-roman", "Ee video chusaka naa doubt clear ayyindi, thanks!", 0),
        ("te-roman", "Em matladutunnav ra pichoda, burra unda?", 1),
        ("te-roman", "Konchem sound penchandi bro, remaining antha bagundi.", 0),
        ("te-roman", "Chetta fellow, time bokka pettav.", 1),
        ("en", "Clean code and very clear walkthrough, appreciate the effort.", 0),
        ("en", "You're an absolute disgrace, get off the internet.", 1),
        ("en", "Honestly I didn't expect this to work on CPU so fast!", 0),
        ("en", "Go screw yourself you miserable troll.", 1),
        ("hi", "यह ट्यूटोरियल शुरुआती लोगों के लिए बहुत मददगार है।", 0),
        ("hi", "तुम जैसे बेवकूफों की वजह से माहौल खराब होता है।", 1),
        ("hin", "Sab kuch step by step samjhaya, thank you bhai.", 0),
        ("hin", "Bilkul bakwas insaan hai tu, shakal mat dikha.", 1),
        ("ta", "தெளிவான விளக்கம், மிகவும் நன்றி சகோ.", 0),
        ("ta", "மூடனே, உளறுவதை நிறுத்து.", 1),
        ("kn", "ತುಂಬಾ ಉಪಯುಕ್ತವಾದ ಮಾಹಿತಿ, ಧನ್ಯವಾದಗಳು.", 0),
        ("kn", "ಮುಚ್ಚು ಬಾಯಿ, ನೀನು ಒಬ್ಬ ಮೂರ್ಖ.", 1),
        ("ml", "വളരെ നന്നായി വിശദീകരിച്ചു, നന്ദി.", 0),
        ("ml", "പോടാ മണ്ടാ, നിനക്ക് ഒന്നും അറിയില്ല.", 1),
        ("bn", "খুব সুন্দরভাবে বুঝিয়েছেন, অসংখ্য ধন্যবাদ।", 0),
        ("bn", "বাজে বকিস না গাধা, চুপ থাক।", 1),
        ("ur-roman", "Bohat hi umda tareeqe se samjhaya hai.", 0),
        ("ur-roman", "Bakwas band kar jahil insaan.", 1),
        ("es", "Muy útil, me ayudó a resolver el error.", 0),
        ("fr", "Explication limpide, merci pour le partage !", 0),
        ("de", "Du bist komplett bescheuert, halt einfach den Mund.", 1),
        ("it", "Grazie mille, video chiarissimo!", 0),
        ("ja", "とても丁寧な説明で助かりました。", 0),
        ("zh", "讲解得很清晰，非常感谢！", 0),
        ("uk", "Чудовий розбір теми, дякую!", 0),
        ("he", "הסבר מצוין וברור, תודה!", 0),
        ("am", "በጣም አመሰግናለሁ ጥሩ ትምህርት ነው።", 0),
        ("tt", "Бик файдалы мәгълүмат, рәхмәт!", 0),
    ]
    for lang, txt, exp in extra:
        rows.append((txt, lang, exp, "synthetic_diagnostic"))

    return rows


def main() -> None:
    dataset = _build_diagnostic_dataset()
    assert len(dataset) >= 300, f"Expected >= 300 diagnostic comments, got {len(dataset)}"

    predictor = V3MultilingualPredictor(require_enabled=False, batch_size=16)
    texts = [r[0] for r in dataset]
    langs = [r[1] for r in dataset]

    detailed = predictor.predict_detailed_batch(texts, languages=langs)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "text",
        "language",
        "expected_label",
        "predicted_label",
        *LABELS,
        "activated_categories",
        "correct",
        "inference_time_ms",
        "annotation_source",
        "review_status",
        "was_truncated",
    ]

    correct_total = 0
    by_lang: dict[str, list[int]] = {}
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for (txt, lang, exp, source), pred in zip(dataset, detailed):
            pred_lbl = 1 if pred["is_toxic"] else 0
            is_correct = int(pred_lbl == exp)
            correct_total += is_correct
            by_lang.setdefault(lang, []).append(is_correct)
            probs = pred["probabilities"]
            writer.writerow(
                {
                    "text": txt,
                    "language": lang,
                    "expected_label": exp,
                    "predicted_label": pred_lbl,
                    **{lbl: probs[lbl] for lbl in LABELS},
                    "activated_categories": "|".join(pred["activated_labels"]),
                    "correct": is_correct,
                    "inference_time_ms": pred["latency_ms"],
                    "annotation_source": source,
                    "review_status": "synthetic_diagnostic_reviewed",
                    "was_truncated": pred["was_truncated"],
                }
            )

    print(f"Wrote {len(dataset)} synthetic diagnostic rows to {OUT_CSV}")
    print(f"Synthetic diagnostic agreement (NOT independent benchmark): {correct_total}/{len(dataset)} ({correct_total / len(dataset):.2%})")
    for lang, vals in sorted(by_lang.items()):
        print(f"  {lang:12s}: {sum(vals):2d}/{len(vals):2d} ({sum(vals)/len(vals):.1%})")


if __name__ == "__main__":
    main()
