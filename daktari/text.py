"""Text normalisation shared by the index builder and the query side.

Kept deliberately simple and dependency-free (no spaCy/NLTK): the offline path must
run inside a slim image with no network, and the LLM path does the real language work.
"""
from __future__ import annotations

import re

from .negation import drop_negated, fold

# Hindi vowel signs are not "\w" in Python; without them every Hindi word falls apart.
_WORD = re.compile(r"(?:\w|[\u0900-\u0963])+")
_CJK = re.compile(r"[\u3400-\u9fff]")

STOP = set(
    """a an the and or of in on at to for with without by from as is are was were be been
    has have had this that these those it its into than then there their them they he she
    his her him you your yours we our us i me my mine not no nor but if so do does did
    done other others specified unspecified due type which who whom what when where how
    per day days week weeks month months year years yr yrs old ago since x c o s
    patient pt pts history hx complains complaint presents presenting review today
    doctor okay ok yes also some any all more most very well like just about after before
    """.split()
)

# Function words and visit small talk in the other index languages. Without these, "vous avez"
# or "por favor" match stray words in WHO terms and drown the clinical words.
STOP |= set(
    """le la les un une des du de et ou en au aux pour par sur dans avec sans est sont ete etre
    avoir ai as avez avons ont vous nous je il elle ils elles on ce cette ces cet mon ma mes votre
    vos son sa ses que qui quoi ne pas plus tres bien oui non depuis jours jour semaine semaines
    mois ans an fait faire bonjour docteur medecin patiente comme mais si tout tous alors avant
    apres chez entre sous peu aussi donc quand encore deja faut va vais
    el los las una unos unas del al y o por con sin es son ha han he hay esta este esto estan
    estoy que quien no si su sus mi mis tu tus se lo le les muy mas pero como desde hace dias dia
    semana semanas meses mes anos ano paciente medico doctora buenos dias tiene tengo entre sobre
    os um uma uns umas do dos da das em no na nos nas ao aos com sem e ou ser estar esta foi tem
    tenho nao sim seu sua seus suas meu minha voce ela ele isso muito mais mas ha dias ontem hoje
    medica bom boa entao ja ainda quando
    der die das den dem des ein eine einen einem einer eines und oder im in am an auf aus bei mit
    nach von vor zu zum zur ist sind war hat haben habe hatte sie er es ich wir ihr ihre ihren
    ihnen mein meine nicht kein keine seit tagen tag wochen woche monate monaten jahre jahren wie
    was auch noch schon sehr aber wenn dann guten herr frau arzt arztin patientin
    na ya wa kwa ni za la cha vya katika hii hiyo sana daktari mgonjwa tangu siku wiki mwezi mwaka
    et al be can could would should will may might must let lets get got go going come take make
    see know think feel feeling say said tell good right really there here now thing things bit
    much many still back down up out over again too even need want one two three four five six
    seven eight nine ten first""".split()
)

# Clinical shorthand -> expansion. General abbreviations of outpatient practice; deliberately
# not keyed to individual dev notes.
ABBREV = {
    "urti": "upper respiratory tract infection",
    "lrti": "lower respiratory tract infection",
    "uti": "urinary tract infection",
    "dvt": "deep vein thrombosis",
    "pe": "pulmonary embolism",
    "af": "atrial fibrillation",
    "t2dm": "type 2 diabetes mellitus",
    "t1dm": "type 1 diabetes mellitus",
    "dm": "diabetes mellitus",
    "gdm": "gestational diabetes mellitus pregnancy",
    "htn": "hypertension",
    "copd": "chronic obstructive pulmonary disease",
    "gerd": "gastro oesophageal reflux disease",
    "gord": "gastro oesophageal reflux disease",
    "pud": "peptic ulcer disease",
    "pid": "pelvic inflammatory disease",
    "bph": "benign prostatic hyperplasia prostate",
    "tb": "tuberculosis",
    "ptb": "pulmonary tuberculosis",
    "oa": "osteoarthritis",
    "ra": "rheumatoid arthritis",
    "chf": "congestive heart failure",
    "ccf": "congestive heart failure",
    "hf": "heart failure",
    "mi": "myocardial infarction",
    "acs": "acute coronary syndrome",
    "cva": "stroke cerebrovascular",
    "tia": "transient ischaemic attack",
    "ckd": "chronic kidney disease",
    "aki": "acute kidney injury",
    "uncomplicated": "without complication",
    "ge": "gastroenteritis",
    "age": "acute gastroenteritis",
    "sam": "severe acute malnutrition",
    "mam": "moderate acute malnutrition",
    "anc": "antenatal supervision pregnancy",
    "pih": "pregnancy induced hypertension",
    "aom": "acute otitis media",
    "ome": "otitis media with effusion",
    "sti": "sexually transmitted infection",
    "std": "sexually transmitted infection",
    "bv": "bacterial vaginosis",
    "ibs": "irritable bowel syndrome",
    "lbp": "low back pain",
    "ida": "iron deficiency anaemia",
    "scd": "sickle cell disease",
    "hiv": "human immunodeficiency virus hiv",
    "aids": "hiv disease",
    "mps": "malaria parasites",
    "mrdt": "malaria rapid diagnostic test",
    "rta": "road traffic accident injury",
    "fx": "fracture",
    "mdd": "depressive disorder", "gad": "generalised anxiety disorder",
    "ptsd": "post traumatic stress disorder", "ocd": "obsessive compulsive disorder",
    "adhd": "attention deficit hyperactivity disorder", "asd": "autism spectrum disorder",
    "stemi": "acute st elevation myocardial infarction",
    "nstemi": "acute non st elevation myocardial infarction", "ihd": "ischaemic heart disease",
    "cad": "coronary artery disease atherosclerosis", "pad": "peripheral arterial disease",
    "svt": "supraventricular tachycardia", "sle": "systemic lupus erythematosus",
    "as": "ankylosing spondylitis", 
    "jia": "juvenile idiopathic arthritis", "snhl": "sensorineural hearing loss",
    "chl": "conductive hearing loss", "osa": "obstructive sleep apnoea",
    "ild": "interstitial lung disease", "cap": "community acquired pneumonia",
    "hap": "hospital acquired pneumonia", "aml": "acute myeloid leukaemia",
    "cml": "chronic myeloid leukaemia", "all": "acute lymphoblastic leukaemia",
    "cll": "chronic lymphocytic leukaemia", "itp": "immune thrombocytopenic purpura",
    "g6pd": "glucose 6 phosphate dehydrogenase deficiency", "hsv": "herpes simplex",
    "hbv": "hepatitis b", "hcv": "hepatitis c", "hpv": "human papillomavirus",
    "pcos": "polycystic ovary syndrome", "aub": "abnormal uterine bleeding",
    "pph": "postpartum haemorrhage", "prom": "premature rupture membranes",
    "pmb": "postmenopausal bleeding", "ed": "erectile dysfunction",
    "bcc": "basal cell carcinoma", "scc": "squamous cell carcinoma",
    "ca": "malignant neoplasm carcinoma", "sah": "subarachnoid haemorrhage",
    "ms": "multiple sclerosis", "nafld": "non alcoholic fatty liver disease",
    "ibd": "inflammatory bowel disease", "gca": "giant cell arteritis",
    "fgm": "female genital mutilation", "fb": "foreign body", "ulcers": "ulcer",
    "dm2": "type 2 diabetes mellitus", "dm1": "type 1 diabetes mellitus", "ar": "allergic rhinitis",
    "hta": "hypertension", "epoc": "chronic obstructive pulmonary disease", "dpoc": "chronic obstructive pulmonary disease",
    "itu": "urinary tract infection", "erge": "gastro oesophageal reflux disease", "drge": "gastro oesophageal reflux disease",
    "sop": "polycystic ovary syndrome",
    "vit": "vitamin", "fe": "iron", "def": "deficiency", "preg": "pregnancy",
    "goitre": "goitre", "peanut": "peanut food", "nut": "nut food",
}
# Lowercase "as", "all", "ed" and "ms" are ordinary words; expand these only when capitalised.
CAPS_ONLY = {"as", "all", "ed", "ms", "ca", "age", "sam", "mam", "cap", "pe", "ra", "ge", "hap",
             "prom", "def", "fe", "ar", "aids", "sop", "pad"}

# Everyday or eponymous wording -> the words WHO uses. Extended after reading misses on the
# tuning sets (dev and synth_v1); synth_v2 was not looked at.
PHRASES = {
    r"low (?:blood )?sugars?": "hypoglycaemia", r"high blood pressure": "hypertension",
    r"heart attack": "myocardial infarction", r"kidney stones?": "calculus of kidney",
    r"kidney infection": "pyelonephritis", r"bladder infection": "cystitis",
    r"water infection": "urinary tract infection", r"chest infection": "respiratory infection",
    r"ear infection": "otitis", r"piles": "haemorrhoids", r"shingles": "zoster",
    r"cold sores?": "herpes simplex labialis", r"ringworm": "dermatophytosis",
    r"athlete'?s foot": "tinea pedis", r"thrush": "candidosis", r"pink eye": "conjunctivitis",
    r"graves'?": "thyrotoxicosis diffuse goitre", r"thin blood|low blood": "anaemia",
    r"whooping cough": "pertussis", r"german measles": "rubella", r"jiggers?": "tungiasis",
    r"heart failure": "congestive heart failure", r"slipped dis[ck]": "disc prolapse",
    r"sugar in pregnancy": "diabetes mellitus in pregnancy", r"miscarriage": "abortion",
    r"swelling|swollen": "oedema", r"nosebleeds?": "epistaxis", r"hives": "urticaria",
    r"wheez\w*": "wheezing", r"tummy": "abdominal", r"sprain(?:ed)?": "strain sprain",
    r"exacerbation|asthma attack|flare": "exacerbation",
    r"underactive thyroid": "hypothyroidism", r"overactive thyroid": "hyperthyroidism",
    r"(?:high|raised) (?:ldl )?cholesterol": "hypercholesterolaemia", r"hay ?fever": "allergic rhinitis due to pollen",
    r"(?<!oesophageal )(?<!esophageal )(?:acid )?reflux(?: disease)?(?! (?:oesophagitis|esophagitis))": "gastro oesophageal reflux disease", r"type two": "type 2 diabetes mellitus",
    r"(?:very )?low vitamin d|vitamin d (?:is |level )?(?:very )?low": "vitamin d deficiency",
    r"(?:tummy|stomach) (?:bug|flu)": "gastroenteritis", r"enlarged prostate": "hyperplasia of prostate",
    r"gall ?stones?": "cholelithiasis", r"bed ?sores?": "pressure ulcer", r"brittle bones?": "osteoporosis",
    r"(?:blood )?clot in (?:the |his |her |your |my )?(?:left |right )?(?:leg|calf)": "deep vein thrombosis of leg",
    r"wear and tear": "osteoarthritis", r"sinus infection": "sinusitis", r"tension headaches?": "tension type headache",
    r"parkinson'?s": "parkinson disease", r"alzheimer'?s": "alzheimer disease dementia",
}
_PHRASES = [(re.compile(rf"\b(?:{k})(?!\w)"), v) for k, v in PHRASES.items()]

# Swahili (and Kenyan Sheng/English) clinical words -> English, applied on the query side only.
# WHO publishes ICD-11 in many languages but not Swahili, so a Swahili note has little to match
# without AI. Common outpatient words only, and not reviewed by a Swahili-speaking clinician.
SW_GLOSS = {
    "homa ya matumbo": "typhoid fever", "homa ya manjano": "yellow fever",
    "homa ya mafua": "influenza", "homa": "fever",
    "kifua kikuu": "tuberculosis", "kikohozi": "cough", "kifaduro": "pertussis whooping cough",
    "mafua": "common cold nasopharyngitis", "nimonia": "pneumonia", "pumu": "asthma",
    "kisukari": "diabetes mellitus", "ugonjwa wa sukari": "diabetes mellitus",
    "shinikizo la damu": "hypertension", "presha": "hypertension",
    "kuhara damu": "dysentery", "kuhara": "diarrhoea", "kutapika": "vomiting",
    "kipindupindu": "cholera", "minyoo": "intestinal helminthiasis worms",
    "maumivu ya tumbo": "abdominal pain", "vidonda vya tumbo": "peptic ulcer",
    "kiungulia": "heartburn reflux", "kufunga choo": "constipation", "bawasiri": "haemorrhoids",
    "maumivu ya kichwa": "headache", "kizunguzungu": "dizziness", "kifafa": "epilepsy",
    "kiharusi": "stroke", "maumivu ya koo": "sore throat pharyngitis",
    "mafindofindo": "tonsillitis", "maumivu ya sikio": "earache otitis",
    "upele": "rash scabies", "funza": "tungiasis jiggers", "jipu": "abscess",
    "kuungua": "burn", "kuvunjika": "fracture", "kidonda": "wound ulcer",
    "maambukizi ya njia ya mkojo": "urinary tract infection", "kaswende": "syphilis",
    "kisonono": "gonorrhoea", "ukimwi": "hiv disease", "vvu": "hiv",
    "surua": "measles", "tetekuwanga": "varicella chickenpox", "matubwitubwi": "mumps",
    "utapiamlo": "malnutrition", "upungufu wa damu": "anaemia",
    "ujauzito": "pregnancy", "mimba": "pregnancy", "saratani": "cancer",
    "mapafu": "respiratory pulmonary lung", "figo": "kidney", "ini": "liver", "ngozi": "skin",
    "ugonjwa wa moyo": "heart disease", "macho mekundu": "red eye conjunctivitis",
}
# Hindi, for the same reason as Swahili: WHO publishes no Hindi ICD-11. Common outpatient words
# only, and not reviewed by a Hindi-speaking clinician.
HI_GLOSS = {
    "डेंगू": "dengue", "मलेरिया": "malaria", "टाइफाइड": "typhoid fever", "टीबी": "tuberculosis", "तपेदिक": "tuberculosis",
    "निमोनिया": "pneumonia", "दमा": "asthma", "अस्थमा": "asthma", "ज़ुकाम": "common cold", "साइनस": "sinusitis",
    "शुगर": "diabetes mellitus", "मधुमेह": "diabetes mellitus", "डायबिटीज": "diabetes mellitus",
    "टाइप 2 डायबिटीज": "type 2 diabetes mellitus", "टाइप 2 मधुमेह": "type 2 diabetes mellitus",
    "हाई बीपी": "hypertension", "ब्लड प्रेशर बढ़ा": "hypertension", "बीपी बढ़ा": "hypertension", "उच्च रक्तचाप": "hypertension",
    "दिल का दौरा": "myocardial infarction", "लकवा": "stroke", "मिर्गी": "epilepsy", "माइग्रेन": "migraine",
    "थायरॉइड कम": "hypothyroidism", "थायराइड कम": "hypothyroidism", "हाइपोथायरॉइड": "hypothyroidism",
    "एसिड रिफ्लक्स": "gastro oesophageal reflux disease", "जीईआरडी": "gastro oesophageal reflux disease",
    "गैस्ट्राइटिस": "gastritis", "बवासीर": "haemorrhoids", "फंक्शनल कब्ज": "functional constipation",
    "कब्ज": "constipation", "दस्त": "diarrhoea", "पीलिया": "jaundice", "पित्त की पथरी": "cholelithiasis",
    "पित्त की थैली में पथरी": "cholelithiasis", "गुर्दे की पथरी": "calculus of kidney", "किडनी की पथरी": "calculus of kidney",
    "पेशाब का इन्फेक्शन": "urinary tract infection", "पेशाब में इन्फेक्शन": "urinary tract infection",
    "यूटीआई": "urinary tract infection", "खून की कमी": "anaemia", "एनीमिया": "anaemia",
    "आयरन की कमी से खून कम": "iron deficiency anaemia", "आयरन की कमी से एनीमिया": "iron deficiency anaemia",
    "विटामिन डी की कमी": "vitamin d deficiency", "दांत में कीड़ा": "dental caries", "दांतों में कीड़ा": "dental caries",
    "दाद": "dermatophytosis", "खुजली की बीमारी": "scabies", "एक्जिमा": "eczema", "मोटापा": "obesity",
    "कमर दर्द": "low back pain", "कमर में दर्द": "low back pain", "गठिया": "arthritis",
    "घुटने का ऑस्टियोआर्थराइटिस": "osteoarthritis of knee", "डिप्रेशन": "depressive disorder", "अवसाद": "depressive disorder",
}
_HI_WORDS = {fold(k): v for k, v in HI_GLOSS.items()}
_HI_RE = re.compile(r"(?<![\w\u0900-\u0963])(" + "|".join(map(re.escape, sorted(_HI_WORDS, key=len, reverse=True))) + r")(?![\w\u0900-\u0963])")
# "(?! bay)": Homa Bay is a Kenyan county, not a fever.
_SW_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, SW_GLOSS), key=len, reverse=True))
                    + r")\b(?!\s+bay\b)")


_ROOM_AIR = re.compile(r"((?:SpO2|SaO2|sats?)[^\n.;,]{0,15}?[ (]|\d ?%? (?:on |in )?)RA\b", re.I)


def gloss(text: str) -> str:
    """Append the English gloss after each Swahili or everyday clinical phrase (the original
    stays, so a phrase that is also English, like 'malaria', is unaffected)."""
    text = re.sub(r"\bPsA\b", "PsA psoriatic arthritis", _ROOM_AIR.sub(r"\1room air", text))
    text = re.sub(r"\b([A-Z]{2,5})\b", lambda m: f"{m.group(1)} {ABBREV[m.group(1).lower()]}"
                  if m.group(1).lower() in CAPS_ONLY else m.group(1), text)
    low = _SW_RE.sub(lambda m: f"{m.group(1)} ({SW_GLOSS[m.group(1)]})", fold(text))
    low = _HI_RE.sub(lambda m: f"{m.group(1)} ({_HI_WORDS[m.group(1)]})", low)
    for rx, eng in _PHRASES:
        low = rx.sub(lambda m: f"{m.group(0)} ({eng})", low)
    return low


def clean(text: str) -> str:
    """Fold, gloss and remove negated findings: the form every search step works on."""
    return drop_negated(gloss(text))


_PLAN = re.compile(r"^\s*(?:p|plan|rx|tx|mgmt|management|treatment|plano|tratamiento|traitement|"
                   r"conduite|therapie|mpango|الخطة|योजना)\s*[:\-]", re.M)
_PLAN_INLINE = re.compile(r"(?:^|[.;\n]\s*)(?:plan|rx|tx|mgmt|plano)\s*[:\-]")


def sections(text: str) -> tuple[str, str]:
    """(everything else, plan). Treatment words describe drugs and follow-up, not the disease."""
    m = _PLAN.search(text) or _PLAN_INLINE.search(text)
    return (text[:m.start()], text[m.start():]) if m else (text, "")


# British/American and common variants folded to the ICD-11 (British) spelling.
SPELL = {
    "anemia": "anaemia", "edema": "oedema", "esophagus": "oesophagus",
    "esophageal": "oesophageal", "esophagitis": "oesophagitis", "diarrhea": "diarrhoea",
    "hemorrhoids": "haemorrhoids", "hemorrhoid": "haemorrhoids", "pediatric": "paediatric",
    "ischemic": "ischaemic", "ischemia": "ischaemia", "tumor": "tumour", "fetal": "foetal",
    "hemorrhage": "haemorrhage", "leukemia": "leukaemia", "candidiasis": "candidosis",
    "dyspnea": "dyspnoea", "hypoglycemia": "hypoglycaemia", "hyperglycemia": "hyperglycaemia",
    "orthopedic": "orthopaedic", "gonorrhea": "gonorrhoea", "dysmenorrhea": "dysmenorrhoea",
    "amenorrhea": "amenorrhoea", "pregnant": "pregnancy", "tonsils": "tonsillitis",
    "hypothyroid": "hypothyroidism", "hypertensive": "hypertension", "diabetic": "diabetes",
    "deficient": "deficiency", "osteoporotic": "osteoporosis", "anaemic": "anaemia", "anemic": "anaemia", "obese": "obesity", "asthmatic": "asthma", "anesthesia": "anaesthesia", "estrogen": "oestrogen",
}

def stem(w: str) -> str:
    """Very light suffix stripping: enough to match plural/adjective variants."""
    w = SPELL.get(w, w)
    for suf in ("ies", "es", "s"):
        if len(w) > 4 and w.endswith(suf) and not w.endswith("ss") and not w.endswith("is"):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def _cjk_bigrams(w: str) -> list[str]:
    """Chinese has no spaces: index character bigrams (and single chars for 1-char words)."""
    if len(w) == 1:
        return [w]
    return [w[i : i + 2] for i in range(len(w) - 1)]


PREFIX = 6  # 0, 5, 6 and 7 were compared: see DECISIONS.md D3


def tokens(s: str, expand: bool = True) -> list[str]:
    """Words, plus the opening letters of long ones ("macrodactilia" and "macrodactyly" share
    "macrod~"), which links cognates and inflections across languages without a dictionary."""
    words = _words(s, expand)
    return words + [w[:PREFIX] + "~" for w in words if PREFIX and len(w) > PREFIX]


def _words(s: str, expand: bool) -> list[str]:
    out = []
    for w in _WORD.findall(fold(s)):
        if _CJK.search(w):
            out.extend(_cjk_bigrams(w))
            continue
        if expand and w in ABBREV and w not in CAPS_ONLY:
            out.extend(stem(x) for x in _WORD.findall(ABBREV[w]) if x not in STOP)
            continue
        if w in STOP or (len(w) < 2 and not w.isdigit()):
            continue
        out.append(stem(w))
    return out


_ASSESS = re.compile(
    r"^\s*(a|ax|assessment|imp|impression|dx|diagnosis|diagnoses|ddx|working dx|"
    r"diagnostic|diagnostico|diagnóstico|diagnostique|impression clinique|التشخيص|"
    r"tathmini|utambuzi)\s*[:\-]\s*(.+)$",  # Swahili: assessment, diagnosis
    re.I | re.M,
)
_INLINE_DX = re.compile(
    r"\b(?:dx|imp|impression|assessment|diagnosis|tathmini|utambuzi)\s*[:\-]?\s*([^.\n]+)", re.I
)
_SPOKEN_DX = re.compile(
    r"\b(?:this is|this looks like|it looks like|you have|you've got|i think (?:it'?s|this is)|"
    r"consistent with|in keeping with|likely|diagnosis is|diagnosed with|what you(?:'re| are) describing is|"
    r"we call (?:it|this)|called|suggests?|shows?|confirms?|points to|c'est|il s'agit d'|vous avez|"
    r"tiene|se trata de|es una?|voce tem|trata-se de|e uma?|sie haben|es handelt sich um|das ist|"
    r"hii ni|una)\s+([^.?!\n]+)",
    re.I,
)


def assessment_spans(text: str) -> list[str]:
    """Pull the clinician's stated diagnosis, where the note has one.

    Typed notes put it after 'A:'/'Dx'/'Imp:'; transcripts put it in the doctor's speech
    ('This is an asthma attack'). These spans get extra weight in the query.
    """
    spans = [m.group(2) for m in _ASSESS.finditer(text)]
    if not spans:
        spans = [m.group(1) for m in _INLINE_DX.finditer(text)]
    if not spans:
        spans = [m.group(1) for m in _SPOKEN_DX.finditer(text)]
    return [s.strip() for s in spans if s.strip()]
