"""
Respiratory conditions database.

Each entry encodes the expected multi-modal clinical presentation:
  audio    — breath sound type, adventitious sounds, intensity
  touch    — percussion note, tactile fremitus, chest expansion
  visual   — respiratory rate range, pattern, accessory muscles, cyanosis

Severity 0=none … 4=critical.
"""

CONDITIONS: dict = {
    "normal": {
        "name": "Normal",
        "description": "Healthy respiratory function.",
        "severity": 0,
        "audio": {
            "breath_sounds": "vesicular",
            "adventitious": [],
            "intensity": "normal",
        },
        "touch": {
            "percussion": "resonant",
            "fremitus": "normal",
            "expansion": "symmetric",
        },
        "visual": {
            "rr_range": (12, 20),
            "pattern": "regular",
            "accessory_muscles": False,
            "cyanosis": False,
        },
        "recommendations": [
            "No treatment required.",
            "Routine wellness monitoring.",
        ],
    },
    "pneumonia": {
        "name": "Pneumonia",
        "description": "Bacterial/viral infection causing lobar consolidation.",
        "severity": 3,
        "audio": {
            "breath_sounds": "bronchial",
            "adventitious": ["crackles", "egophony"],
            "intensity": "increased over consolidation",
        },
        "touch": {
            "percussion": "dull",
            "fremitus": "increased",
            "expansion": "reduced affected side",
        },
        "visual": {
            "rr_range": (22, 35),
            "pattern": "tachypneic",
            "accessory_muscles": True,
            "cyanosis": False,
        },
        "recommendations": [
            "Antibiotics (empirical then culture-directed).",
            "Chest X-ray / CT confirmation.",
            "Supplemental oxygen if SpO2 <94%.",
            "Physiotherapy for secretion clearance.",
        ],
    },
    "asthma": {
        "name": "Asthma",
        "description": "Reversible bronchospasm and airway hyper-reactivity.",
        "severity": 2,
        "audio": {
            "breath_sounds": "vesicular",
            "adventitious": ["expiratory wheeze", "polyphonic wheeze"],
            "intensity": "prolonged expiration",
        },
        "touch": {
            "percussion": "hyperresonant",
            "fremitus": "decreased",
            "expansion": "reduced bilateral",
        },
        "visual": {
            "rr_range": (18, 30),
            "pattern": "prolonged expiration",
            "accessory_muscles": True,
            "cyanosis": False,
        },
        "recommendations": [
            "Short-acting beta-2 agonist (salbutamol) for acute relief.",
            "Inhaled corticosteroids for maintenance.",
            "Identify and avoid triggers.",
            "Spirometry for severity grading.",
        ],
    },
    "copd": {
        "name": "COPD / Emphysema",
        "description": "Chronic airflow obstruction with air trapping.",
        "severity": 3,
        "audio": {
            "breath_sounds": "diminished",
            "adventitious": ["expiratory wheeze", "coarse crackles"],
            "intensity": "globally reduced",
        },
        "touch": {
            "percussion": "hyperresonant",
            "fremitus": "decreased",
            "expansion": "reduced bilateral",
        },
        "visual": {
            "rr_range": (16, 26),
            "pattern": "barrel chest / pursed-lip breathing",
            "accessory_muscles": True,
            "cyanosis": False,
        },
        "recommendations": [
            "Long-acting bronchodilators (LABA + LAMA).",
            "Smoking cessation — highest impact intervention.",
            "Pulmonary rehabilitation.",
            "Annual influenza vaccination.",
        ],
    },
    "pleural_effusion": {
        "name": "Pleural Effusion",
        "description": "Fluid accumulation in the pleural cavity.",
        "severity": 3,
        "audio": {
            "breath_sounds": "absent / diminished at base",
            "adventitious": ["pleural rub"],
            "intensity": "decreased at base",
        },
        "touch": {
            "percussion": "stony dull",
            "fremitus": "decreased",
            "expansion": "reduced affected side",
        },
        "visual": {
            "rr_range": (16, 24),
            "pattern": "splinted / shallow",
            "accessory_muscles": False,
            "cyanosis": False,
        },
        "recommendations": [
            "Chest ultrasound to quantify fluid.",
            "Diagnostic thoracentesis if cause unknown.",
            "Treat underlying cause (heart failure, malignancy, infection).",
            "Therapeutic drainage if haemodynamically significant.",
        ],
    },
    "pneumothorax": {
        "name": "Pneumothorax",
        "description": "Air in the pleural space causing lung collapse.",
        "severity": 4,
        "audio": {
            "breath_sounds": "absent affected side",
            "adventitious": [],
            "intensity": "absent",
        },
        "touch": {
            "percussion": "hyperresonant",
            "fremitus": "absent",
            "expansion": "absent affected side",
        },
        "visual": {
            "rr_range": (22, 38),
            "pattern": "asymmetric / distressed",
            "accessory_muscles": True,
            "cyanosis": False,
        },
        "recommendations": [
            "URGENT: Decompress if tension (needle thoracocentesis 2nd ICS, MCL).",
            "Chest drain insertion.",
            "High-flow oxygen.",
            "Serial CXR to confirm re-expansion.",
        ],
    },
    "bronchitis": {
        "name": "Acute Bronchitis",
        "description": "Inflammation of the bronchial tubes, typically viral.",
        "severity": 1,
        "audio": {
            "breath_sounds": "vesicular",
            "adventitious": ["rhonchi", "coarse crackles"],
            "intensity": "normal",
        },
        "touch": {
            "percussion": "resonant",
            "fremitus": "normal",
            "expansion": "symmetric",
        },
        "visual": {
            "rr_range": (14, 22),
            "pattern": "regular",
            "accessory_muscles": False,
            "cyanosis": False,
        },
        "recommendations": [
            "Rest and adequate hydration.",
            "Paracetamol / NSAIDs for symptom relief.",
            "Antibiotics only if bacterial superinfection confirmed.",
            "Avoid smoking.",
        ],
    },
    "pulmonary_edema": {
        "name": "Pulmonary Oedema",
        "description": "Fluid flooding the alveoli, usually from cardiac failure.",
        "severity": 4,
        "audio": {
            "breath_sounds": "bronchial",
            "adventitious": ["fine bilateral crackles", "wheeze"],
            "intensity": "increased bilateral",
        },
        "touch": {
            "percussion": "dull bilateral bases",
            "fremitus": "increased",
            "expansion": "reduced bilateral",
        },
        "visual": {
            "rr_range": (24, 40),
            "pattern": "tachypneic / distressed / orthopnoeic",
            "accessory_muscles": True,
            "cyanosis": True,
        },
        "recommendations": [
            "URGENT: Sit patient upright.",
            "High-flow oxygen / NIV.",
            "IV furosemide (diuresis).",
            "IV nitrates if systolic BP permits.",
            "Treat underlying cardiac cause.",
        ],
    },
}

# ── Enumerated value sets (used in feature extraction) ────────────────────────

PERCUSSION_SCALE = {
    "flat": 1,
    "stony dull": 2,
    "dull": 3,
    "resonant": 4,
    "hyperresonant": 5,
}

FREMITUS_SCALE = {"absent": 0, "decreased": 1, "normal": 2, "increased": 3}

BREATHING_PATTERNS = [
    "regular",
    "tachypneic",
    "bradypneic",
    "prolonged expiration",
    "barrel chest / pursed-lip breathing",
    "splinted / shallow",
    "asymmetric / distressed",
    "tachypneic / distressed / orthopnoeic",
]

SEVERITY_LABELS = {0: "None", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Critical"}

CONDITION_KEYS = list(CONDITIONS.keys())
