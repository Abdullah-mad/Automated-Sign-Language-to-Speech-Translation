"""Draw the Easy Alphabet diagram (EASY_SIGNS_DIAGRAM.png)."""
from PIL import Image, ImageDraw, ImageFont

PATTERNS = [
    ("A",(0,1,0,0,0)),("B",(0,1,1,0,0)),("C",(0,1,1,1,0)),("D",(0,1,1,1,1)),
    ("E",(1,1,1,1,1)),("F",(1,1,0,0,0)),("G",(1,1,1,0,0)),("H",(1,1,1,1,0)),
    ("I",(1,0,0,0,1)),("J",(0,0,0,0,1)),("K",(1,0,0,0,0)),("L",(0,0,0,0,0)),
    ("M",(0,1,0,0,1)),
]
NAMES = ["Angootha","Index","Middle","Ring","Pinky"]
W,H = 1680, 2790
img = Image.new("RGB",(W,H),(18,24,32))
d = ImageDraw.Draw(img)
def font(size,bold=False):
    path="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(path,size)
d.text((W//2,55),"EASY ALPHABET DIAGRAM",font=font(54,True),fill=(255,220,80),anchor="mm")
d.text((W//2,115),"Peela = ungli KHULI   |   Khali = ungli BAND",font=font(30),fill=(230,230,230),anchor="mm")

def draw_hand(cx,cy,scale,pattern):
    pw,ph=64*scale,62*scale
    d.rounded_rectangle([cx-pw/2,cy,cx+pw/2,cy+ph],radius=14*scale,fill=(245,200,150),outline=(120,80,40),width=max(2,int(3*scale)))
    lengths=[58,66,60,44]
    for i in range(4):
        fx=cx-pw/2+(i+0.5)*(pw/4); fw=13*scale
        if pattern[i+1]:
            d.rounded_rectangle([fx-fw/2,cy-lengths[i]*scale,fx+fw/2,cy+6*scale],radius=max(1,int(fw/2)-1),fill=(255,210,60),outline=(120,80,40),width=max(2,int(3*scale)))
        else:
            d.rounded_rectangle([fx-fw/2,cy-16*scale,fx+fw/2,cy+8*scale],radius=max(1,int(fw/2)-1),fill=(90,90,100),outline=(160,160,170),width=max(2,int(2*scale)))
    if pattern[0]:
        d.line([cx-pw/2,cy+ph*0.55,cx-pw/2-34*scale,cy-8*scale],fill=(255,210,60),width=int(15*scale))
        d.ellipse([cx-pw/2-42*scale,cy-16*scale,cx-pw/2-26*scale,cy],fill=(255,210,60),outline=(120,80,40),width=2)
    else:
        d.line([cx-pw/2,cy+ph*0.6,cx-pw/2+16*scale,cy+ph*0.35],fill=(90,90,100),width=int(13*scale))

def card(x,y,w,h,letter,pattern,two_hands):
    d.rounded_rectangle([x,y,x+w,y+h],radius=18,fill=(32,42,56),outline=(90,110,140),width=2)
    d.text((x+34,y+36),letter,font=font(46,True),fill=(255,220,80),anchor="mm")
    if two_hands:
        draw_hand(x+w-52,y+58,0.42,(1,1,1,1,1))
        d.text((x+w-52,y+128),"+ khula\nhaath",font=font(17),fill=(160,230,180),anchor="mm",align="center")
        draw_hand(x+w//2-28,y+118,1.05,pattern)
    else:
        draw_hand(x+w//2,y+118,1.15,pattern)
    open_names=[NAMES[i] for i,v in enumerate(pattern) if v]
    label=" + ".join(open_names) if open_names else "Mutthi"
    words=label.split(" + "); lines=[]; cur=""
    for word in words:
        cand=(cur+" + "+word).strip(" +")
        if len(cand)>18 and cur: lines.append(cur); cur=word
        else: cur=cand
    if cur: lines.append(cur)
    d.text((x+w//2,y+h-42),"\n".join(lines),font=font(19),fill=(225,225,225),anchor="mm",align="center")

def section(title,letters,two_hands,y):
    d.text((60,y),title,font=font(38,True),fill=(140,230,170)); y+=58
    cols=7; cw=(W-120-(cols-1)*16)//cols; ch=300
    for idx,(letter,pattern) in enumerate(letters):
        row,col=divmod(idx,cols)
        card(60+col*(cw+16),y+row*(ch+16),cw,ch,letter,pattern,two_hands)
    return y+2*ch+16

y=section("EK HAATH  =  A se M",PATTERNS,False,165)
second=[(chr(ord(l)+13),p) for l,p in PATTERNS]
y=section("DO HAATH (doosra khula)  =  N se Z",second,True,y+42)
NUMBERS=[("1",(0,1,0,0,0)),("2",(0,1,1,0,0)),("3",(0,1,1,1,0)),("4",(0,1,1,1,1)),
("5",(1,1,1,1,1)),("6",(1,1,0,0,0)),("7",(1,1,1,0,0)),("8",(1,1,1,1,0)),
("9",(1,0,0,0,1)),("0",(0,0,0,0,1))]
d.text((60,y+42),"NUMBERS 0-9  (doosra haath MUTTHI)",font=font(38,True),fill=(255,190,120))
ny=y+100; cols=5; cw=(W-120-(cols-1)*16)//cols; ch=300
for idx,(num,pattern) in enumerate(NUMBERS):
    row,col=divmod(idx,cols); x=60+col*(cw+16); yy=ny+row*(ch+16)
    d.rounded_rectangle([x,yy,x+cw,yy+ch],radius=18,fill=(42,36,32),outline=(190,140,90),width=2)
    d.text((x+38,yy+42),num,font=font(54,True),fill=(255,200,120),anchor="mm")
    draw_hand(x+cw//2-42,yy+118,1.05,pattern)
    draw_hand(x+cw-58,yy+104,0.62,(0,0,0,0,0))
    d.text((x+cw-58,yy+190),"+ mutthi",font=font(19),fill=(255,180,180),anchor="mm")
    open_names=[NAMES[i] for i,v in enumerate(pattern) if v]
    label=" + ".join(open_names)
    words=label.split(" + "); lines=[]; cur=""
    for word in words:
        cand=(cur+" + "+word).strip(" +")
        if len(cand)>20 and cur: lines.append(cur); cur=word
        else: cur=cand
    if cur: lines.append(cur)
    d.text((x+cw//2,yy+ch-42),"\n".join(lines),font=font(19),fill=(225,225,225),anchor="mm",align="center")
special_y=ny+2*ch+48
sx,sy,sw,sh=60,special_y,520,165
d.rounded_rectangle([sx,sy,sx+sw,sy+sh],radius=18,fill=(32,56,42),outline=(120,230,160),width=3)
draw_hand(sx+120,sy+78,0.95,(1,0,0,0,0))
draw_hand(sx+235,sy+78,0.95,(1,0,0,0,0))
d.text((sx+405,sy+58),"SPACEBAR",font=font(34,True),fill=(160,255,190),anchor="mm")
d.text((sx+405,sy+108),"Dono angoothe upar",font=font(22),fill=(230,230,230),anchor="mm")
bx,by,bw,bh=600,special_y,520,165
d.rounded_rectangle([bx,by,bx+bw,by+bh],radius=18,fill=(56,36,36),outline=(255,150,150),width=3)
draw_hand(bx+120,by+78,0.95,(0,0,0,0,0))
draw_hand(bx+235,by+78,0.95,(0,0,0,0,0))
d.text((bx+405,by+58),"BACKSPACE",font=font(34,True),fill=(255,180,180),anchor="mm")
d.text((bx+405,by+108),"Dono mutthiyan",font=font(22),fill=(230,230,230),anchor="mm")
ex,ey,ew,eh=1140,special_y,480,165
d.rounded_rectangle([ex,ey,ex+ew,ey+eh],radius=18,fill=(36,44,70),outline=(150,180,255),width=3)
draw_hand(ex+105,ey+78,0.95,(0,1,0,0,0))
draw_hand(ex+215,ey+78,0.95,(0,1,0,0,0))
d.text((ex+375,ey+58),"ENTER",font=font(38,True),fill=(180,205,255),anchor="mm")
d.text((ex+375,ey+108),"Dono index upar",font=font(22),fill=(230,230,230),anchor="mm")
d.text((W//2,H-38),"Sign 1 second pakdo - letter likh jayega",font=font(28),fill=(200,200,200),anchor="mm")
img.save("EASY_SIGNS_DIAGRAM.png")
print("saved EASY_SIGNS_DIAGRAM.png")
