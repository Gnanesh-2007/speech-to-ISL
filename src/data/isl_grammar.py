"""
Linguistic rule engine and grammar converter for Indian Sign Language (ISL).
Converts English syntax (SVO) into ISL grammatical structures (SOV, Topic-Comment,
WH-words at end, auxiliary verb elimination, negative markers at end).
"""

import re
from typing import List, Dict, Tuple, Optional

# English auxiliary verbs and filler words omitted in ISL
ENGLISH_STOPWORDS_ISL = {
    'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',
    'the', 'a', 'an',
    'do', 'does', 'did',
    'have', 'has', 'had',
    'to', 'of', 'for', 'in', 'on', 'at', 'by', 'with', 'about',
    'will', 'shall', 'would', 'should', 'could', 'can', 'may', 'might', 'must',
    'that', 'this', 'these', 'those', 'there', 'it', 'its'
}

# Pronoun mapping
PRONOUN_MAP = {
    'i': 'ME',
    'me': 'ME',
    'my': 'ME',
    'mine': 'ME',
    'myself': 'ME',
    'you': 'YOU',
    'your': 'YOU',
    'yours': 'YOU',
    'yourself': 'YOU',
    'we': 'WE',
    'us': 'WE',
    'our': 'WE',
    'ours': 'WE',
    'he': 'YOU',
    'she': 'YOU',
    'they': 'WE',
    'them': 'WE'
}

# Question particle mapping
QUESTION_WORDS = {
    'where': 'WHERE',
    'what': 'WHAT',
    'when': 'WHEN',
    'why': 'WHY',
    'who': 'WHO',
    'how': 'HOW',
    'how much': 'COST',
    'how many': 'COST',
    'which': 'WHAT'
}

# Lexical mapping for compound and common terms
KEYWORD_MAPPINGS = {
    'library': 'LIBRARY',
    'hospital': 'HOSPITAL',
    'classroom': 'CLASSROOM',
    'class': 'CLASSROOM',
    'doctor': 'DOCTOR',
    'teacher': 'TEACHER',
    'professor': 'TEACHER',
    'student': 'STUDENT',
    'help': 'HELP',
    'assist': 'HELP',
    'assistance': 'HELP',
    'need help': 'HELP',
    'name': 'NAME',
    'time': 'TIME',
    'clock': 'TIME',
    'today': 'TODAY',
    'tomorrow': 'TOMORROW',
    'yesterday': 'YESTERDAY',
    'emergency': 'EMERGENCY',
    'urgent': 'EMERGENCY',
    'danger': 'EMERGENCY',
    'water': 'WATER',
    'drink': 'WATER',
    'food': 'FOOD',
    'eat': 'FOOD',
    'meal': 'FOOD',
    'yes': 'YES',
    'no': 'NO',
    'not': 'NO',
    'good': 'GOOD',
    'great': 'GOOD',
    'fine': 'GOOD',
    'bad': 'BAD',
    'poor': 'BAD',
    'meet': 'MEET',
    'meeting': 'MEET',
    'sign': 'SIGN',
    'sign language': 'SIGN',
    'isl': 'SIGN',
    'learn': 'LEARN',
    'study': 'LEARN',
    'bus': 'BUS_STAND',
    'bus stand': 'BUS_STAND',
    'bus stop': 'BUS_STAND',
    'train': 'RAILWAY_STATION',
    'railway': 'RAILWAY_STATION',
    'railway station': 'RAILWAY_STATION',
    'cost': 'COST',
    'price': 'COST',
    'money': 'COST',
    'understand': 'UNDERSTAND',
    'know': 'UNDERSTAND',
    'thank': 'THANK_YOU',
    'thanks': 'THANK_YOU',
    'thank you': 'THANK_YOU',
    'please': 'PLEASE',
    'hello': 'HELLO',
    'hi': 'HELLO',
    'hey': 'HELLO'
}

def clean_english_text(text: str) -> str:
    """Clean and normalize raw spoken English text."""
    if not text:
        return ''
    text = text.lower().strip()
    contractions = {
        r"can't": 'can not',
        r"won't": 'will not',
        r"n't": ' not',
        r"'re": ' are',
        r"'s": ' is',
        r"'d": ' would',
        r"'ll": ' will',
        r"'ve": ' have',
        r"'m": ' am'
    }
    for pattern, repl in contractions.items():
        text = re.sub(pattern, repl, text)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def rule_based_isl_gloss(text: str) -> List[str]:
    """
    Linguistic transformation from English sentence to ISL gloss sequence:
    1. Extracts Question words (moves to end)
    2. Identifies Negation (moves to end)
    3. Retains subject and topic objects
    4. Eliminates auxiliary words
    """
    cleaned = clean_english_text(text)
    if not cleaned:
        return []
        
    words = cleaned.split()
    glosses = []
    question_particle = None
    negation_particle = None
    
    i = 0
    while i < len(words):
        if i + 1 < len(words):
            two_word = f"{words[i]} {words[i+1]}"
            if two_word in KEYWORD_MAPPINGS:
                val = KEYWORD_MAPPINGS[two_word]
                if val not in glosses:
                    glosses.append(val)
                i += 2
                continue
            if two_word in QUESTION_WORDS:
                question_particle = QUESTION_WORDS[two_word]
                i += 2
                continue
                
        w = words[i]
        
        if w in QUESTION_WORDS:
            question_particle = QUESTION_WORDS[w]
            i += 1
            continue
            
        if w in ['not', 'never', 'no', 'dont', 'doesnt', 'didnt', 'cannot']:
            negation_particle = 'NO'
            i += 1
            continue
            
        if w in KEYWORD_MAPPINGS:
            val = KEYWORD_MAPPINGS[w]
            if val not in glosses:
                glosses.append(val)
            i += 1
            continue
            
        if w in PRONOUN_MAP:
            val = PRONOUN_MAP[w]
            if val not in glosses:
                glosses.append(val)
            i += 1
            continue
            
        if w not in ENGLISH_STOPWORDS_ISL and len(w) > 1:
            glosses.append(w.upper())
            
        i += 1
        
    if negation_particle:
        glosses.append(negation_particle)
        
    if question_particle:
        if question_particle in glosses:
            glosses.remove(question_particle)
        glosses.append(question_particle)
        
    cleaned_glosses = []
    for g in glosses:
        if not cleaned_glosses or cleaned_glosses[-1] != g:
            cleaned_glosses.append(g)
            
    return cleaned_glosses if cleaned_glosses else ['HELLO']
