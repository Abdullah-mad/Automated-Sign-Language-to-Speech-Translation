# Automated Sign Language to Speech Translation

Camera ke saamne sign banao, program sign ko pehchan kar screen par text likhe
ga aur awaaz mein bolay ga.

## Easy Alphabet (aasaan signs)

Camera se sab se saaf pehchan ke liye hamare apne **Easy Alphabet** signs bhi
hain: 13 finger patterns ek haath se A-M, doosra haath khula saath rakh kar
N-Z, doosra haath mutthi rakh kar numbers 0-9, aur spacebar, backspace aur
enter ke apne signs. Poori guide [EASY_SIGNS_GUIDE.md](EASY_SIGNS_GUIDE.md) mein hai.
Chalane ke liye `--easy` lagao:

```powershell
.\venv\Scripts\python.exe main.py --easy --camera 0
```

### Easy Signs Diagram

![Easy Alphabet, Numbers, Spacebar, Backspace aur Enter ka diagram](EASY_SIGNS_DIAGRAM.png)

## Alphabet Guide

Konsa alphabet kis sign se banta hai, is ki Roman Urdu guide
[`ALPHABET_GUIDE.md`](ALPHABET_GUIDE.md) mein hai. Us mein ASL ke A-Z saare
letters, confuse honay wale letters ka farq, aur har letter ka data collect
karne ka tareeqa diya gaya hai.

## Flow

```text
Camera -> MediaPipe hand landmarks (21 points per hand)
       -> Random Forest classifier -> stable sign check
       -> sentence builder -> text-to-speech
```

Ye pehla version **static signs** ke liye hai: ek ya do haathon ki woh position
jo thori dair pakdi ja sakay. Jo signs movement se bante hain, un ke liye baad
mein sequence model (maslan LSTM) lage ga.

## Setup (Windows PowerShell)

Python 3.11 recommended hai.

```powershell
cd sign-language-to-speech
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Step 1: Har sign ka data collect karo

Saare 24 static ASL letters (J aur Z movement wale hain, woh baad mein) ek
ke baad ek collect karne ke liye sirf ek command hai. Har letter ki window
khud khule gi, sign banao aur **SPACE** dabao:

```powershell
.\venv\Scripts\python.exe collect_all.py --samples 200 --camera 0
```

Sirf kuch signs chahiyein to naam de do, maslan
`collect_all.py --labels A B C L Y Hello Thank_You --camera 0`.

Ek sign alag se collect karna ho to `collect_data.py` hai. Recording ke
doran haath ko thora hilao, angle aur camera se distance badlo, taake model
sirf ek exact pose yaad na kare.

```powershell
.\venv\Scripts\python.exe collect_data.py --label Hello --samples 300 --camera 0
.\venv\Scripts\python.exe collect_data.py --label Thank_You --samples 300 --camera 0
.\venv\Scripts\python.exe collect_data.py --label Yes --samples 300 --camera 0
.\venv\Scripts\python.exe collect_data.py --label No --samples 300 --camera 0
.\venv\Scripts\python.exe collect_data.py --label Help --samples 300 --camera 0
```

Phone ko IP Webcam bana kar use karna ho to `--camera 0` ki jagah us ka video
URL do, bilkul AI Scrolling ki tarah.

## Step 2: Model train karo

```powershell
.\venv\Scripts\python.exe train.py
```

Ye validation accuracy dikha kar `model.pkl` bana de ga.

## Step 3: Live chalao

```powershell
.\venv\Scripts\python.exe main.py --camera 0
```

Sign ko taqreeban **1 second** pakde rakho. Program ghalat flicker rokne ke
liye pehle prediction ko stable honay deta hai, phir sign text mein add
karke bolta hai. Letters aapas mein jud kar **words** banate hain
(A + B + C = ABC), aur word wale signs space ke saath judte hain.

Program har detected letter ko us window mein **type** bhi kar deta hai jo
us waqt selected ho. Chrome khol kar search bar ya chat box par click karo,
camera window peeche rehne do, aur signs banao, letters wahan likhte jayenge.
Typing band karni ho to `--no-type` lagao.

- **ENTER / S**: poora sentence bolo
- **SPACE**: words ke darmiyan space do
- **BACKSPACE**: aakhri letter hatao
- **C**: sentence clear karo
- **Q**: band karo
- Wahi sign dobara add karna ho to haath thori dair camera se hatao

## Files

- `collect_all.py` — saare signs ek ke baad ek collect karta hai
- `collect_data.py` — ek sign ke labelled samples collect karta hai
- `train.py` — Random Forest model train karta hai
- `main.py` — live camera, recognition, sentence aur speech
- `common.py` — data collection aur live mode ke liye same landmark features
- `data/` — collect kiye hue samples (`Hello.npy`, `Yes.npy`, ...)
