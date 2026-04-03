# app.py
from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

app = Flask(__name__)

# 1. Training Dataset (Tum isme aur data add kar sakte ho)
# 1. High-Quality Training Dataset for Mental Health Journal
data = [
    # 🌟 HAPPY (Joy, Gratitude, Excitement)
    ("I feel so happy and energetic today!", "Happy"),
    ("Everything is going great, I loved my day.", "Happy"),
    ("I accomplished all my goals and I am proud.", "Happy"),
    ("Had a wonderful time hanging out with my friends.", "Happy"),
    ("I feel so grateful for the little things in life.", "Happy"),
    ("Today was absolutely amazing and beautiful.", "Happy"),
    ("I woke up feeling refreshed and ready to take on the world.", "Happy"),
    ("Got some really good news today, I am on cloud nine!", "Happy"),
    ("I feel at peace and genuinely content with my life right now.", "Happy"),
    ("Laughed so hard today, it was such a fun day.", "Happy"),
    ("I crushed my workout and feel incredibly strong.", "Happy"),
    ("A stranger complimented me and it made my entire week.", "Happy"),
    ("I cooked a delicious meal and really enjoyed it.", "Happy"),
    ("Feeling very optimistic about the future.", "Happy"),
    ("Just wrapped up a great project, feeling very satisfied.", "Happy"),

    # 🌧️ SAD (Depression, Loneliness, Grief)
    ("I am feeling very sad and lonely today.", "Sad"),
    ("I want to cry, nothing is working out for me.", "Sad"),
    ("I feel so hopeless and depressed, it's heavy.", "Sad"),
    ("It feels like no one understands me, I am all alone.", "Sad"),
    ("I miss my old life, everything feels so empty right now.", "Sad"),
    ("I don't have the energy to get out of bed today.", "Sad"),
    ("My heart feels heavy and I just want to disappear.", "Sad"),
    ("Everything feels meaningless and dull.", "Sad"),
    ("I experienced a loss and the grief is unbearable.", "Sad"),
    ("I feel like a failure, I keep messing things up.", "Sad"),
    ("Tears just keep falling, I feel so broken inside.", "Sad"),
    ("I am physically and emotionally exhausted.", "Sad"),
    ("Nobody cares about me, I feel completely invisible.", "Sad"),
    ("I let someone down and I can't forgive myself.", "Sad"),
    ("The world feels so dark and cold today.", "Sad"),

    # 😰 ANXIOUS (Stress, Panic, Overthinking)
    ("My heart is beating so fast, I am extremely stressed.", "Anxious"),
    ("I have an exam tomorrow and I am scared to death.", "Anxious"),
    ("I am overthinking every single detail right now.", "Anxious"),
    ("I feel overwhelmed with the amount of work I have.", "Anxious"),
    ("I can't breathe properly, I think I am having a panic attack.", "Anxious"),
    ("My mind won't stop racing, I can't focus on anything.", "Anxious"),
    ("I am so worried about the future and what will happen.", "Anxious"),
    ("I feel a tight knot in my stomach out of nervousness.", "Anxious"),
    ("Too many things are happening at once, I can't handle it.", "Anxious"),
    ("I am terrified of making a mistake.", "Anxious"),
    ("I feel restless and jittery, can't sit still.", "Anxious"),
    ("Social situations make me so nervous and sweaty.", "Anxious"),
    ("I am constantly on edge, waiting for something bad to happen.", "Anxious"),
    ("My chest feels tight and my hands are shaking.", "Anxious"),
    ("I have a big presentation and the anxiety is killing me.", "Anxious"),

    # 😡 ANGRY (Frustration, Rage, Annoyance)
    ("I am so angry right now, I absolutely hate this.", "Angry"),
    ("Someone yelled at me and I am completely furious.", "Angry"),
    ("This is so unfair, I am so mad at the system.", "Angry"),
    ("People are so annoying and inconsiderate.", "Angry"),
    ("I just want to scream and break something.", "Angry"),
    ("My boss was so rude to me, my blood is boiling.", "Angry"),
    ("I am losing my patience, everything is irritating me.", "Angry"),
    ("Why do people have to be so incredibly stupid?", "Angry"),
    ("I got into a huge fight and I am raging.", "Angry"),
    ("I feel completely disrespected and insulted.", "Angry"),
    ("Nothing is working the way it should, I am frustrated.", "Angry"),
    ("I was betrayed and I am filled with resentment.", "Angry"),
    ("Traffic was horrible and it ruined my mood completely.", "Angry"),
    ("I am tired of people taking advantage of me.", "Angry"),
    ("I am absolutely disgusted by what happened today.", "Angry"),

    # 😐 OKAY (Neutral, Routine, Calm)
    ("Just a normal day, nothing special happened.", "Okay"),
    ("I am feeling neutral today, neither good nor bad.", "Okay"),
    ("Did my chores, went to work, came back. Routine day.", "Okay"),
    ("It was a quiet and calm day, fairly average.", "Okay"),
    ("Nothing to complain about, just living life.", "Okay"),
    ("Today was fine, just going through the motions.", "Okay"),
    ("A typical Tuesday, got my tasks done.", "Okay"),
    ("I feel fine, not overly excited but not sad either.", "Okay"),
    ("Just chilling at home, a very standard day.", "Okay"),
    ("Things are okay, just taking it one step at a time.", "Okay"),
    ("A balanced day, had lunch, watched some TV.", "Okay"),
    ("Status quo maintained, nothing new to report.", "Okay"),
    ("I am perfectly okay, just existing peacefully.", "Okay"),
    ("An uneventful day, which is sometimes nice.", "Okay"),
    ("Just a regular workday, feeling completely average.", "Okay")
]
texts, labels = zip(*data)

# 2. Train the Model
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(texts, labels)
print("✅ Python ML Model Ready!")

@app.route('/predict', methods=['POST'])
def predict_mood():
    req_data = request.get_json()
    if not req_data or 'text' not in req_data:
        return jsonify({'error': 'No text provided'}), 400

    journal_text = req_data['text']
    predicted_mood = model.predict([journal_text])[0]

    return jsonify({'predicted_mood': predicted_mood})

if __name__ == '__main__':
    app.run(port=5000, debug=True)