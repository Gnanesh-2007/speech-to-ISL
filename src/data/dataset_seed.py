"""
Seed dataset containing authentic English to ISL sentence mappings
categorized across 10 distinct domains, semantic intents, and speaker IDs.
"""

SEMANTIC_CATEGORIES = [
    "GREETING",
    "COURTESY",
    "LOCATION",
    "ASSISTANCE",
    "EMERGENCY",
    "EDUCATION",
    "TIME",
    "DAILY_LIFE",
    "COMMERCE",
    "COGNITION"
]

RAW_DATA_SAMPLES = [
    # 1. GREETINGS & SOCIAL
    {"id": "G001", "speaker": "SPK_A", "category": "GREETING", "english": "Hello, good morning.", "gloss": "HELLO GOOD MORNING", "split": "train"},
    {"id": "G002", "speaker": "SPK_B", "category": "GREETING", "english": "Hi, how are you?", "gloss": "HELLO YOU HOW", "split": "train"},
    {"id": "G003", "speaker": "SPK_C", "category": "GREETING", "english": "Nice to meet you.", "gloss": "MEET YOU GOOD", "split": "train"},
    {"id": "G004", "speaker": "SPK_D", "category": "GREETING", "english": "Good evening to all of you.", "gloss": "EVENING GOOD YOU ALL", "split": "train"},
    {"id": "G005", "speaker": "SPK_A", "category": "GREETING", "english": "Welcome to our university.", "gloss": "COLLEGE WELCOME", "split": "train"},
    {"id": "G006", "speaker": "SPK_B", "category": "GREETING", "english": "Goodbye, see you tomorrow.", "gloss": "TOMORROW MEET GOODBYE", "split": "val"},
    {"id": "G007", "speaker": "SPK_C", "category": "GREETING", "english": "Have a wonderful day ahead.", "gloss": "TODAY GOOD WISH", "split": "train"},
    {"id": "G008", "speaker": "SPK_D", "category": "GREETING", "english": "Good afternoon everyone.", "gloss": "AFTERNOON GOOD ALL", "split": "train"},
    {"id": "G009", "speaker": "SPK_E", "category": "GREETING", "english": "Hello friend, nice to see you today.", "gloss": "HELLO FRIEND MEET TODAY GOOD", "split": "unseen"},
    {"id": "G010", "speaker": "SPK_E", "category": "GREETING", "english": "Greetings, how is your health?", "gloss": "HELLO HEALTH HOW", "split": "unseen"},
    {"id": "G011", "speaker": "SPK_A", "category": "GREETING", "english": "Hi there, hope you are doing well.", "gloss": "HELLO YOU GOOD HOPE", "split": "train"},
    {"id": "G012", "speaker": "SPK_B", "category": "GREETING", "english": "Good night, take care.", "gloss": "NIGHT GOOD TAKE_CARE", "split": "test"},

    # 2. COURTESY & RESPECT
    {"id": "CR01", "speaker": "SPK_A", "category": "COURTESY", "english": "Thank you very much for your help.", "gloss": "HELP YOU THANK_YOU", "split": "train"},
    {"id": "CR02", "speaker": "SPK_B", "category": "COURTESY", "english": "Please forgive me for the mistake.", "gloss": "MISTAKE FORGIVE PLEASE", "split": "train"},
    {"id": "CR03", "speaker": "SPK_C", "category": "COURTESY", "english": "Excuse me, can I pass through?", "gloss": "EXCUSE PASS PLEASE", "split": "train"},
    {"id": "CR04", "speaker": "SPK_D", "category": "COURTESY", "english": "I am truly grateful for your kindness.", "gloss": "KINDNESS YOUR ME THANK_YOU", "split": "train"},
    {"id": "CR05", "speaker": "SPK_A", "category": "COURTESY", "english": "You are welcome anytime.", "gloss": "WELCOME ANYTIME", "split": "val"},
    {"id": "CR06", "speaker": "SPK_B", "category": "COURTESY", "english": "Please take your seat.", "gloss": "SEAT SIT PLEASE", "split": "train"},
    {"id": "CR07", "speaker": "SPK_C", "category": "COURTESY", "english": "Sorry for being late today.", "gloss": "TODAY LATE SORRY", "split": "train"},
    {"id": "CR08", "speaker": "SPK_D", "category": "COURTESY", "english": "Much appreciation for your support.", "gloss": "SUPPORT YOU THANK_YOU", "split": "test"},
    {"id": "CR09", "speaker": "SPK_E", "category": "COURTESY", "english": "Kindly accept my apologies.", "gloss": "APOLOGIZE ME PLEASE", "split": "unseen"},

    # 3. LOCATIONS & DIRECTIONS
    {"id": "L001", "speaker": "SPK_A", "category": "LOCATION", "english": "Where is the library?", "gloss": "LIBRARY WHERE", "split": "train"},
    {"id": "L002", "speaker": "SPK_B", "category": "LOCATION", "english": "Can you tell me where the library is?", "gloss": "LIBRARY WHERE", "split": "train"},
    {"id": "L003", "speaker": "SPK_C", "category": "LOCATION", "english": "Where is the classroom located?", "gloss": "CLASSROOM WHERE", "split": "train"},
    {"id": "L004", "speaker": "SPK_D", "category": "LOCATION", "english": "Where is the nearest hospital?", "gloss": "HOSPITAL WHERE", "split": "train"},
    {"id": "L005", "speaker": "SPK_A", "category": "LOCATION", "english": "How do I reach the bus stand?", "gloss": "BUS_STAND WHERE", "split": "val"},
    {"id": "L006", "speaker": "SPK_B", "category": "LOCATION", "english": "Where is the railway station?", "gloss": "RAILWAY_STATION WHERE", "split": "test"},
    {"id": "L007", "speaker": "SPK_C", "category": "LOCATION", "english": "Which way is the university canteen?", "gloss": "CANTEEN FOOD WHERE", "split": "train"},
    {"id": "L008", "speaker": "SPK_D", "category": "LOCATION", "english": "Is the police station near here?", "gloss": "POLICE_STATION NEAR WHERE", "split": "train"},
    {"id": "L009", "speaker": "SPK_A", "category": "LOCATION", "english": "Where is the computer laboratory?", "gloss": "COMPUTER LAB WHERE", "split": "train"},
    {"id": "L010", "speaker": "SPK_B", "category": "LOCATION", "english": "Show me the way to the auditorium.", "gloss": "AUDITORIUM WAY SHOW PLEASE", "split": "train"},
    {"id": "L011", "speaker": "SPK_C", "category": "LOCATION", "english": "Where is the administrative office?", "gloss": "OFFICE ADMIN WHERE", "split": "val"},
    {"id": "L012", "speaker": "SPK_D", "category": "LOCATION", "english": "How far is the metro station from here?", "gloss": "METRO_STATION DISTANCE WHERE", "split": "train"},
    {"id": "L013", "speaker": "SPK_E", "category": "LOCATION", "english": "I am looking for the college hospital.", "gloss": "HOSPITAL WHERE", "split": "unseen"},
    {"id": "L014", "speaker": "SPK_E", "category": "LOCATION", "english": "Could you show me where the reading library is situated?", "gloss": "LIBRARY WHERE", "split": "unseen"},
    {"id": "L015", "speaker": "SPK_E", "category": "LOCATION", "english": "Where can I find the student hostel building?", "gloss": "HOSTEL BUILDING WHERE", "split": "unseen"},

    # 4. ASSISTANCE & SUPPORT
    {"id": "A001", "speaker": "SPK_A", "category": "ASSISTANCE", "english": "I need help finding my class.", "gloss": "ME CLASSROOM HELP NEED", "split": "train"},
    {"id": "A002", "speaker": "SPK_B", "category": "ASSISTANCE", "english": "Please assist the student.", "gloss": "STUDENT HELP PLEASE", "split": "train"},
    {"id": "A003", "speaker": "SPK_C", "category": "ASSISTANCE", "english": "I do not understand sign language.", "gloss": "ME SIGN NOT_UNDERSTAND", "split": "train"},
    {"id": "A004", "speaker": "SPK_D", "category": "ASSISTANCE", "english": "Can you explain this again?", "gloss": "AGAIN EXPLAIN PLEASE", "split": "val"},
    {"id": "A005", "speaker": "SPK_A", "category": "ASSISTANCE", "english": "Do you understand me?", "gloss": "ME YOU UNDERSTAND", "split": "test"},
    {"id": "A006", "speaker": "SPK_B", "category": "ASSISTANCE", "english": "Can someone help me carry this bag?", "gloss": "BAG CARRY HELP PLEASE", "split": "train"},
    {"id": "A007", "speaker": "SPK_C", "category": "ASSISTANCE", "english": "I need an interpreter for the meeting.", "gloss": "MEETING INTERPRETER ME NEED", "split": "train"},
    {"id": "A008", "speaker": "SPK_D", "category": "ASSISTANCE", "english": "Please speak slowly and clearly.", "gloss": "SLOW SPEAK PLEASE", "split": "train"},
    {"id": "A009", "speaker": "SPK_A", "category": "ASSISTANCE", "english": "Can you write it down on paper?", "gloss": "PAPER WRITE PLEASE", "split": "train"},
    {"id": "A010", "speaker": "SPK_B", "category": "ASSISTANCE", "english": "I need guidance with my registration.", "gloss": "REGISTRATION GUIDANCE ME NEED", "split": "val"},
    {"id": "A011", "speaker": "SPK_E", "category": "ASSISTANCE", "english": "Could you please help me fill this application form?", "gloss": "FORM FILL HELP PLEASE", "split": "unseen"},
    {"id": "A012", "speaker": "SPK_E", "category": "ASSISTANCE", "english": "I do not know how to proceed, please assist.", "gloss": "HOW DO NOT_KNOW HELP PLEASE", "split": "unseen"},

    # 5. EMERGENCY & MEDICAL
    {"id": "E001", "speaker": "SPK_C", "category": "EMERGENCY", "english": "This is an emergency, call a doctor immediately.", "gloss": "EMERGENCY DOCTOR CALL", "split": "train"},
    {"id": "E002", "speaker": "SPK_D", "category": "EMERGENCY", "english": "I need a doctor right now.", "gloss": "DOCTOR ME NEED NOW", "split": "train"},
    {"id": "E003", "speaker": "SPK_A", "category": "EMERGENCY", "english": "Take him to the hospital urgently.", "gloss": "HOSPITAL GO EMERGENCY", "split": "val"},
    {"id": "E004", "speaker": "SPK_B", "category": "EMERGENCY", "english": "Call an ambulance quickly.", "gloss": "AMBULANCE CALL QUICK", "split": "train"},
    {"id": "E005", "speaker": "SPK_C", "category": "EMERGENCY", "english": "There is a fire in the building.", "gloss": "BUILDING FIRE EMERGENCY", "split": "train"},
    {"id": "E006", "speaker": "SPK_D", "category": "EMERGENCY", "english": "The patient cannot breathe.", "gloss": "PATIENT BREATHE CANNOT EMERGENCY", "split": "train"},
    {"id": "E007", "speaker": "SPK_A", "category": "EMERGENCY", "english": "I have severe chest pain.", "gloss": "ME CHEST PAIN SEVERE", "split": "test"},
    {"id": "E008", "speaker": "SPK_B", "category": "EMERGENCY", "english": "Call the police immediately.", "gloss": "POLICE CALL NOW", "split": "train"},
    {"id": "E009", "speaker": "SPK_C", "category": "EMERGENCY", "english": "Someone met with an accident on the road.", "gloss": "ROAD ACCIDENT HAPPEN HELP", "split": "train"},
    {"id": "E010", "speaker": "SPK_D", "category": "EMERGENCY", "english": "Where can I buy emergency medicine?", "gloss": "MEDICINE EMERGENCY BUY WHERE", "split": "val"},
    {"id": "E011", "speaker": "SPK_E", "category": "EMERGENCY", "english": "Urgent medical assistance required at the hospital.", "gloss": "HOSPITAL EMERGENCY DOCTOR HELP", "split": "unseen"},
    {"id": "E012", "speaker": "SPK_E", "category": "EMERGENCY", "english": "Critical danger, evacuate immediately.", "gloss": "DANGER CRITICAL EVACUATE QUICK", "split": "unseen"},

    # 6. EDUCATION & ACADEMICS
    {"id": "ED01", "speaker": "SPK_A", "category": "EDUCATION", "english": "The teacher is inside the classroom.", "gloss": "TEACHER CLASSROOM INSIDE", "split": "train"},
    {"id": "ED02", "speaker": "SPK_B", "category": "EDUCATION", "english": "The student is learning Indian Sign Language.", "gloss": "STUDENT SIGN LEARN", "split": "train"},
    {"id": "ED03", "speaker": "SPK_C", "category": "EDUCATION", "english": "I want to learn sign language.", "gloss": "ME SIGN LEARN WANT", "split": "train"},
    {"id": "ED04", "speaker": "SPK_D", "category": "EDUCATION", "english": "Where is our teacher today?", "gloss": "TODAY TEACHER WHERE", "split": "val"},
    {"id": "ED05", "speaker": "SPK_A", "category": "EDUCATION", "english": "Students must go to the library.", "gloss": "STUDENT LIBRARY GO", "split": "test"},
    {"id": "ED06", "speaker": "SPK_B", "category": "EDUCATION", "english": "The examination starts at nine in the morning.", "gloss": "MORNING EXAM START TIME", "split": "train"},
    {"id": "ED07", "speaker": "SPK_C", "category": "EDUCATION", "english": "I submitted my homework to the professor.", "gloss": "HOMEWORK PROFESSOR SUBMIT FINISH", "split": "train"},
    {"id": "ED08", "speaker": "SPK_D", "category": "EDUCATION", "english": "We are studying computer science and deep learning.", "gloss": "WE COMPUTER SCIENCE DEEP_LEARNING LEARN", "split": "train"},
    {"id": "ED09", "speaker": "SPK_A", "category": "EDUCATION", "english": "Please return this book to the library.", "gloss": "BOOK LIBRARY RETURN PLEASE", "split": "train"},
    {"id": "ED010", "speaker": "SPK_B", "category": "EDUCATION", "english": "Which chapter are we reading today?", "gloss": "TODAY BOOK CHAPTER READ WHICH", "split": "val"},
    {"id": "ED011", "speaker": "SPK_C", "category": "EDUCATION", "english": "The lecture on mathematics was very interesting.", "gloss": "MATH LECTURE GOOD INTERESTING", "split": "train"},
    {"id": "ED012", "speaker": "SPK_E", "category": "EDUCATION", "english": "Are all students studying in the classroom?", "gloss": "STUDENT CLASSROOM LEARN", "split": "unseen"},
    {"id": "ED013", "speaker": "SPK_E", "category": "EDUCATION", "english": "The professor is teaching artificial intelligence in room four.", "gloss": "PROFESSOR AI TEACH ROOM", "split": "unseen"},

    # 7. TIME, CALENDAR & SCHEDULE
    {"id": "T001", "speaker": "SPK_A", "category": "TIME", "english": "What is the time now?", "gloss": "NOW TIME WHAT", "split": "train"},
    {"id": "T002", "speaker": "SPK_B", "category": "TIME", "english": "What time will the class start?", "gloss": "CLASSROOM START TIME WHAT", "split": "train"},
    {"id": "T003", "speaker": "SPK_C", "category": "TIME", "english": "We will meet tomorrow morning.", "gloss": "TOMORROW WE MEET", "split": "train"},
    {"id": "T004", "speaker": "SPK_D", "category": "TIME", "english": "Did you come yesterday?", "gloss": "YESTERDAY YOU COME", "split": "val"},
    {"id": "T005", "speaker": "SPK_A", "category": "TIME", "english": "The library closes today at five.", "gloss": "TODAY LIBRARY CLOSE TIME", "split": "test"},
    {"id": "T006", "speaker": "SPK_B", "category": "TIME", "english": "I will visit my family next week.", "gloss": "NEXT_WEEK FAMILY VISIT ME", "split": "train"},
    {"id": "T007", "speaker": "SPK_C", "category": "TIME", "english": "The meeting is scheduled for Monday afternoon.", "gloss": "MONDAY AFTERNOON MEETING TIME", "split": "train"},
    {"id": "T008", "speaker": "SPK_D", "category": "TIME", "english": "How long will this presentation take?", "gloss": "PRESENTATION TIME HOW_MUCH", "split": "train"},
    {"id": "T009", "speaker": "SPK_A", "category": "TIME", "english": "We finished our project yesterday evening.", "gloss": "YESTERDAY EVENING PROJECT FINISH", "split": "val"},
    {"id": "T010", "speaker": "SPK_B", "category": "TIME", "english": "What is the date today?", "gloss": "TODAY DATE WHAT", "split": "train"},
    {"id": "T011", "speaker": "SPK_E", "category": "TIME", "english": "When does the railway train arrive tomorrow?", "gloss": "TOMORROW RAILWAY_STATION WHEN", "split": "unseen"},
    {"id": "T012", "speaker": "SPK_E", "category": "TIME", "english": "At what hour will the seminar conclude today?", "gloss": "TODAY SEMINAR END TIME WHAT", "split": "unseen"},

    # 8. DAILY LIFE & FOOD
    {"id": "D001", "speaker": "SPK_A", "category": "DAILY_LIFE", "english": "I want to drink water.", "gloss": "ME WATER DRINK WANT", "split": "train"},
    {"id": "D002", "speaker": "SPK_B", "category": "DAILY_LIFE", "english": "Where can I get good food?", "gloss": "FOOD GOOD WHERE", "split": "train"},
    {"id": "D003", "speaker": "SPK_C", "category": "DAILY_LIFE", "english": "Is the food good or bad?", "gloss": "FOOD GOOD BAD WHAT", "split": "train"},
    {"id": "D004", "speaker": "SPK_D", "category": "DAILY_LIFE", "english": "Yes, I agree with you.", "gloss": "YES ME YOU AGREE", "split": "val"},
    {"id": "D005", "speaker": "SPK_A", "category": "DAILY_LIFE", "english": "No, I do not want that.", "gloss": "NO ME WANT NO", "split": "test"},
    {"id": "D006", "speaker": "SPK_B", "category": "DAILY_LIFE", "english": "I am feeling very hungry right now.", "gloss": "NOW ME HUNGRY VERY", "split": "train"},
    {"id": "D007", "speaker": "SPK_C", "category": "DAILY_LIFE", "english": "Please give me a cup of hot tea.", "gloss": "TEA HOT GIVE PLEASE", "split": "train"},
    {"id": "D008", "speaker": "SPK_D", "category": "DAILY_LIFE", "english": "I am going home to take rest.", "gloss": "HOME GO REST ME", "split": "train"},
    {"id": "D009", "speaker": "SPK_A", "category": "DAILY_LIFE", "english": "Do you want to eat lunch together?", "gloss": "LUNCH TOGETHER EAT WANT YOU", "split": "train"},
    {"id": "D010", "speaker": "SPK_B", "category": "DAILY_LIFE", "english": "Today the weather is very pleasant.", "gloss": "TODAY WEATHER GOOD VERY", "split": "val"},
    {"id": "D011", "speaker": "SPK_E", "category": "DAILY_LIFE", "english": "Could you please pass the drinking water bottle?", "gloss": "WATER BOTTLE GIVE PLEASE", "split": "unseen"},
    {"id": "D012", "speaker": "SPK_E", "category": "DAILY_LIFE", "english": "I need some healthy vegetarian meal.", "gloss": "FOOD VEG HEALTHY ME NEED", "split": "unseen"},

    # 9. COMMERCE, SHOPPING & MONEY
    {"id": "C001", "speaker": "SPK_B", "category": "COMMERCE", "english": "How much does this cost?", "gloss": "COST HOW_MUCH", "split": "train"},
    {"id": "C002", "speaker": "SPK_C", "category": "COMMERCE", "english": "What is the price of this book?", "gloss": "BOOK COST WHAT", "split": "train"},
    {"id": "C003", "speaker": "SPK_D", "category": "COMMERCE", "english": "Can I pay using online mobile banking?", "gloss": "ONLINE MONEY PAY CAN", "split": "train"},
    {"id": "C004", "speaker": "SPK_A", "category": "COMMERCE", "english": "Do you accept credit card payments?", "gloss": "CARD MONEY ACCEPT CAN", "split": "val"},
    {"id": "C005", "speaker": "SPK_B", "category": "COMMERCE", "english": "This item is too expensive for me.", "gloss": "ITEM COST HIGH VERY", "split": "test"},
    {"id": "C006", "speaker": "SPK_C", "category": "COMMERCE", "english": "Please give me the payment receipt.", "gloss": "RECEIPT BILL GIVE PLEASE", "split": "train"},
    {"id": "C007", "speaker": "SPK_D", "category": "COMMERCE", "english": "I want to buy two tickets for the train.", "gloss": "TRAIN TICKET TWO BUY WANT", "split": "train"},
    {"id": "C008", "speaker": "SPK_A", "category": "COMMERCE", "english": "Where is the nearest bank ATM counter?", "gloss": "ATM BANK WHERE", "split": "train"},
    {"id": "C009", "speaker": "SPK_B", "category": "COMMERCE", "english": "Can you offer a discount on this purchase?", "gloss": "DISCOUNT COST REDUCE CAN", "split": "val"},
    {"id": "C010", "speaker": "SPK_E", "category": "COMMERCE", "english": "What is the total bill amount for these items?", "gloss": "ITEMS TOTAL COST WHAT", "split": "unseen"},
    {"id": "C011", "speaker": "SPK_E", "category": "COMMERCE", "english": "Can I get a refund for this damaged product?", "gloss": "MONEY REFUND RETURN CAN", "split": "unseen"},

    # 10. COGNITION, OPINION & EMOTIONS
    {"id": "CG01", "speaker": "SPK_A", "category": "COGNITION", "english": "I understand the concept completely.", "gloss": "CONCEPT ME UNDERSTAND FULL", "split": "train"},
    {"id": "CG02", "speaker": "SPK_B", "category": "COGNITION", "english": "I do not understand what you said.", "gloss": "YOU SAY ME NOT_UNDERSTAND", "split": "train"},
    {"id": "CG03", "speaker": "SPK_C", "category": "COGNITION", "english": "What is your opinion about this idea?", "gloss": "IDEA YOUR OPINION WHAT", "split": "train"},
    {"id": "CG04", "speaker": "SPK_D", "category": "COGNITION", "english": "I think this solution is correct.", "gloss": "SOLUTION RIGHT ME THINK", "split": "train"},
    {"id": "CG05", "speaker": "SPK_A", "category": "COGNITION", "english": "I am feeling very happy today.", "gloss": "TODAY ME HAPPY VERY", "split": "val"},
    {"id": "CG06", "speaker": "SPK_B", "category": "COGNITION", "english": "Do not worry, everything will be fine.", "gloss": "WORRY NO EVERYTHING GOOD", "split": "test"},
    {"id": "CG07", "speaker": "SPK_C", "category": "COGNITION", "english": "I remember meeting you in the library.", "gloss": "LIBRARY MEET REMEMBER ME", "split": "train"},
    {"id": "CG08", "speaker": "SPK_D", "category": "COGNITION", "english": "I forgot where I kept my key.", "gloss": "KEY WHERE FORGET ME", "split": "train"},
    {"id": "CG09", "speaker": "SPK_E", "category": "COGNITION", "english": "I am completely confused about the instructions.", "gloss": "INSTRUCTION CONFUSED NOT_UNDERSTAND", "split": "unseen"},
    {"id": "CG010", "speaker": "SPK_E", "category": "COGNITION", "english": "Do you believe this approach will succeed?", "gloss": "APPROACH SUCCESS BELIEVE YOU", "split": "unseen"}
]
