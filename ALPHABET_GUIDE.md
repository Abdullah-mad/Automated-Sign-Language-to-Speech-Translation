# ASL Alphabet Guide (A-Z)

Ye guide American Sign Language (ASL) ke one-hand manual alphabet ke liye hai.
Zyada tar letters mein hatheli camera / saamne wale shakhs ki taraf rakho aur
haath kandhay ki height ke qareeb rakho. Left hand use karna hai to saari
shapes mirror kar lo.

Visual chart ke liye ye page kholo:
https://lilfreetools.com/sign-language-alphabet

| Letter | Sign kaise banao |
|---|---|
| A | Mutthi band karo, angootha index finger ke side par seedha rakho. |
| B | Chaar fingers seedhi aur mili hui upar rakho, angootha hatheli ke saamne fold karo. |
| C | Fingers aur angoothay ko curve karke C ki shape banao. |
| D | Index finger upar rakho, baaki fingers ki nokain angoothay se mila kar circle banao. |
| E | Chaaron fingers ki nokain neeche mod kar angoothay par rakho, angootha hatheli ke saamne rakho. |
| F | Index finger aur angoothay ki nok mila kar circle banao, baaki teen fingers upar rakho. |
| G | Index finger aur angootha side ki taraf point karo, dono taqreeban parallel rakho. |
| H | Index aur middle finger mila kar side ki taraf point karo. |
| I | Mutthi band karo aur sirf choti finger (pinky) seedhi upar rakho. |
| J | Pehle I wali shape banao, phir pinky se hawa mein J draw karo. Ye movement wala sign hai. |
| K | Index finger upar, middle finger thora aage ki taraf, angoothay ki nok dono ke darmiyan middle finger ko touch kare. |
| L | Index finger upar aur angootha side par bahar rakho, L ki shape bane gi. |
| M | Index, middle aur ring finger ko angoothay ke upar fold karo. |
| N | Index aur middle finger ko angoothay ke upar fold karo. |
| O | Saari fingers ki nokain angoothay se mila kar O ki shape banao. |
| P | Pehle K wali shape banao, phir haath ko is tarah ghumao ke fingers neeche point karein. |
| Q | Pehle G wali shape banao, phir index finger aur angootha neeche point karo. |
| R | Index aur middle finger upar rakho aur dono ko cross karo. |
| S | Mutthi band karo, angootha fingers ke saamne across rakho. |
| T | Mutthi band karo, angoothay ki nok index aur middle finger ke darmiyan se bahar nikalo. |
| U | Index aur middle finger upar aur bilkul mili hui rakho. |
| V | Index aur middle finger upar rakho aur dono ko V ki shape mein kholo. |
| W | Index, middle aur ring finger upar khol kar rakho, angoothay se pinky ko dabao. |
| X | Index finger ko hook ki tarah modo, baaki fingers mutthi mein rakho. |
| Y | Angootha aur pinky bahar rakho, darmiyan wali teen fingers fold karo. |
| Z | Index finger se hawa mein Z draw karo. Ye movement wala sign hai. |

## Confuse honay wale letters

- **A, S, T:** teeno mutthi jaisay hain, farq angoothay ki position ka hai.
- **M aur N:** M mein teen fingers angoothay par hoti hain, N mein do.
- **U, V, R:** U mein fingers mili hui, V mein khuli hui, R mein crossed hoti hain.
- **K aur P:** shape aik jaisi hai, K upar point karta hai aur P neeche.
- **G aur Q:** shape aik jaisi hai, G side par point karta hai aur Q neeche.
- **I aur J:** J, I wali shape se movement ke saath banta hai.

## Hamare current model ke liye note

Current starter model static hand shape pehchanta hai. Is liye pehle
**J aur Z ke baghair 24 letters** collect karna asaan aur zyada accurate hoga.
J aur Z ke liye baad mein movement/sequence model add karein ge.

Saare 24 static letters ek ke baad ek collect karne ke liye ek hi command hai:

```powershell
.\venv\Scripts\python.exe collect_all.py --samples 200 --camera 0
```

Har letter ki window khud khule gi. Sign banao, **SPACE** dabao, aur samples
poore honay par agla letter khud aa jayega. Phone wala camera ho to
`--camera 0` ki jagah IP Webcam ka address likho.

Ek letter alag se collect karna ho to:

```powershell
.\venv\Scripts\python.exe collect_data.py --label A --samples 200 --camera 0
```
