"""Generate the editable 16:9 DeepFace Analytics final presentation."""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "docs" / "deepface_analytics_final_presentation.pptx"
N = RGBColor(10, 24, 48); N2 = RGBColor(18, 39, 70)
C = RGBColor(31, 191, 196); B = RGBColor(75, 142, 255)
R = RGBColor(255, 108, 98); G = RGBColor(58, 190, 140)
Y = RGBColor(247, 190, 70); W = RGBColor(247, 250, 252)
M = RGBColor(170, 187, 207); I = RGBColor(22, 35, 52)
P = RGBColor(234, 241, 248)


def rect(s, x, y, w, h, fill, rounded=True, line=None):
    q = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else
                           MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                           Inches(w), Inches(h))
    q.fill.solid(); q.fill.fore_color.rgb = fill
    q.line.color.rgb = line or fill
    return q


def txt(s, value, x, y, w, h, size=18, color=I, bold=False,
        align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    q = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    f = q.text_frame; f.clear(); f.word_wrap = True
    f.margin_left = f.margin_right = Inches(.04)
    f.margin_top = f.margin_bottom = Inches(.03)
    f.vertical_anchor = valign
    p = f.paragraphs[0]; p.text = value; p.alignment = align
    p.font.name = "Aptos"; p.font.size = Pt(size); p.font.bold = bold
    p.font.color.rgb = color
    return q


def pic(s, path, x, y, w, h):
    path = Path(path)
    if not path.exists(): raise FileNotFoundError(path)
    with Image.open(path) as im: iw, ih = im.size
    scale = min(w / iw, h / ih); dw, dh = iw * scale, ih * scale
    return s.shapes.add_picture(str(path), Inches(x + (w-dw)/2),
                                Inches(y + (h-dh)/2), Inches(dw), Inches(dh))


def base(prs, title="", num=0, dark=False, section=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = N if dark else W
    if title:
        txt(s, title, .55, .28, 11.7, .55, 27, W if dark else N, True)
        rect(s, .57, .92, .72, .05, C, False)
    if section:
        txt(s, section.upper(), 10.7, .36, 1.9, .23, 9, C if dark else B,
            True, PP_ALIGN.RIGHT)
    if num: txt(s, f"{num:02d}", 12.35, 7.05, .4, .2, 9, M, True, PP_ALIGN.RIGHT)
    return s


def footer(s):
    txt(s, "DeepFace Analytics · Deep Learning Project", .58, 7.07, 5, .18,
        8, RGBColor(130, 150, 172))


def circ(s, label, x, y, d, fill, size=15):
    q = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    q.fill.solid(); q.fill.fore_color.rgb = fill; q.line.color.rgb = fill
    txt(s, label, x, y, d, d, size, N if fill == C else W, True,
        PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)


def arrow(s, x1, y1, x2, y2, color=C):
    q = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                               Inches(x2), Inches(y2))
    q.line.color.rgb = color; q.line.width = Pt(1.5); q.line.end_arrowhead = True


def bullets(s, items, x, y, w, h, size=16, color=I):
    q = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    f = q.text_frame; f.clear(); f.word_wrap = True
    f.margin_left = f.margin_right = Inches(.04)
    for k, item in enumerate(items):
        p = f.paragraphs[0] if k == 0 else f.add_paragraph()
        p.text = "●  " + item; p.font.name = "Aptos"; p.font.size = Pt(size)
        p.font.color.rgb = color; p.space_after = Pt(9)
    return q


def card(s, title, value, detail, x, y, w, accent):
    rect(s, x, y, w, 1.42, N2)
    rect(s, x, y, .08, 1.42, accent, False)
    txt(s, title, x+.22, y+.14, w-.35, .22, 11, M, True)
    txt(s, value, x+.22, y+.43, w-.35, .42, 25, W, True)
    txt(s, detail, x+.22, y+1.01, w-.35, .22, 10, M)


def pill(s, label, x, y, w):
    rect(s, x, y, w, .38, P)
    txt(s, label, x, y+.02, w, .28, 11, N, True, PP_ALIGN.CENTER)


def dcard(s, title, sub, stats, img, x):
    rect(s, x, 1.25, 3.0, 5.05, W, line=RGBColor(213, 224, 234))
    rect(s, x, 1.25, 3.0, .08, C, False)
    txt(s, title, x+.2, 1.45, 2.6, .3, 18, N, True)
    txt(s, sub, x+.2, 1.8, 2.6, .2, 9, B, True)
    pic(s, img, x+.12, 2.15, 2.76, 1.45)
    bullets(s, stats, x+.25, 3.85, 2.5, 1.9, 12, RGBColor(65, 82, 100))


def bars(s, title, labels, a, b, x, y, w, h, maxv=1.0, lower=False):
    txt(s, title, x, y, w, .25, 14, N, True)
    ph = h-.68
    for i, lab in enumerate(labels):
        gw = w/len(labels); bx=x+i*gw+gw*.23; bw=gw*.2
        for j, (v, col) in enumerate(((a[i], M),(b[i], C))):
            bh=ph*v/maxv
            rect(s,bx+j*(bw+.08),y+.42+ph-bh,bw,bh,col)
            txt(s,f"{v:.3f}",bx+j*(bw+.08)-.08,y+.2+ph-bh,bw+.16,.2,
                8,N,True,PP_ALIGN.CENTER)
        txt(s,lab,x+i*gw,y+.47+ph,gw,.2,8,N,True,PP_ALIGN.CENTER)
    txt(s,"Lower is better" if lower else "Higher is better",x,y+h-.08,w,.16,
        8,B,True,PP_ALIGN.RIGHT)


def build():
    prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
    # 1
    s=base(prs,num=1,dark=True); rect(s,0,0,.16,7.5,C,False)
    txt(s,"DEEPFACE",.72,.62,3,.3,14,C,True)
    txt(s,"Analytics",.68,1.02,6.3,.85,47,W,True)
    txt(s,"Emotion · Age · Gender Label · Mask · Eyeglasses",.72,2.0,6.6,.4,19,M)
    txt(s,"A multi-model facial analysis system built with PyTorch",
        .72,2.58,6.2,.4,17,W)
    for i,(a,col) in enumerate([("E",R),("A",Y),("G",B),("M",G),("GL",C)]):
        circ(s,a,.75+i*.85,3.4,.62,col,11 if a=="GL" else 14)
    pic(s,FIG/"emotion/resnet18_transfer_gradcam.png",7.25,.65,5.55,4.35)
    rect(s,7.55,5.18,5,1.35,N2)
    txt(s,"[Student 1]  ·  [Student 2]",7.8,5.45,4.5,.28,15,W,True,PP_ALIGN.CENTER)
    txt(s,"Deep Learning · [University] · July 2026",7.8,5.9,4.5,.25,11,M,
        align=PP_ALIGN.CENTER)
    # 2
    s=base(prs,"One face. Five observable predictions.",2,False,"Problem")
    txt(s,"Most classroom projects solve one task.",.62,1.2,6,.4,25,N,True)
    txt(s,"This project combines five independently evaluated models.",
        .62,1.68,6,.4,18,RGBColor(65,83,103))
    for i,(a,b,col) in enumerate([("Emotion","7 classes",R),("Estimated age","regression",Y),
        ("Gender label","UTKFace",B),("Mask status","binary",G),("Eyeglasses","binary",C)]):
        x=.55+i*2.5; circ(s,str(i+1),x+.78,2.85,.7,col)
        txt(s,a,x,3.72,2.25,.28,15,N,True,PP_ALIGN.CENTER)
        txt(s,b,x,4.06,2.25,.2,10,RGBColor(105,121,138),align=PP_ALIGN.CENTER)
    rect(s,1.08,5.2,11.1,1.1,N)
    txt(s,"CENTRAL CHALLENGE",1.38,5.48,1.9,.22,11,C,True)
    txt(s,"No single public dataset provides all five reliable labels.",
        3.3,5.38,8.35,.4,20,W,True); footer(s)
    # 3
    s=base(prs,"From image to five-model inference",3,True,"System")
    for x,h,b,col in [(.45,"INPUT","upload / camera",B),(2.48,"DETECT","MTCNN + landmarks",C),
                      (4.52,"ALIGN","224 px crop",Y)]:
        rect(s,x,2.5,1.58,1.25,N2); rect(s,x,2.5,1.58,.08,col,False)
        txt(s,h,x+.1,2.77,1.38,.2,10,col,True,PP_ALIGN.CENTER)
        txt(s,b,x+.1,3.1,1.38,.3,13,W,True,PP_ALIGN.CENTER)
    arrow(s,2.08,3.1,2.42,3.1); arrow(s,4.1,3.1,4.46,3.1)
    tasks=[("Emotion","96 · gray→RGB",R),("Age","96 · RGB",Y),("Gender","96 · RGB",B),
           ("Mask","96 · RGB",G),("Glasses","64 · RGB · τ=.87",C)]
    txt(s,"TASK-SPECIFIC BRANCHES",7.0,1.25,3.5,.25,11,C,True,PP_ALIGN.CENTER)
    for i,(a,b,col) in enumerate(tasks):
        yy=1.75+i*.85; rect(s,7,yy,3.45,.62,N2); rect(s,7,yy,.07,.62,col,False)
        txt(s,a,7.2,yy+.15,1,.2,13,W,True); txt(s,b,8.25,yy+.16,1.95,.18,9,M,
            align=PP_ALIGN.RIGHT); arrow(s,6.18,3.12,6.95,yy+.31,col)
    rect(s,11.1,2.3,1.65,1.65,C)
    txt(s,"OUTPUT",11.25,2.56,1.35,.2,10,N,True,PP_ALIGN.CENTER)
    txt(s,"cards\nJSON\nannotation",11.25,2.9,1.35,.7,14,N,True,PP_ALIGN.CENTER)
    for i,(_,_,col) in enumerate(tasks): arrow(s,10.5,2.06+i*.85,11.03,3.1,col)
    txt(s,"Shared detection · independent models · aggregated result",
        1.2,6.45,11,.35,18,W,True,PP_ALIGN.CENTER)
    # 4
    s=base(prs,"Four datasets form the task portfolio",4,False,"Data")
    dcard(s,"FER2013","EMOTION",["35,887 original","35,293 retained","7 classes · 48×48"],
          FIG/"fer2013/sample_images.png",.35)
    dcard(s,"UTKFace","AGE + GENDER",["23,708 canonical","23,314 retained","Age 1–116"],
          FIG/"utkface/sample_images.png",3.55)
    dcard(s,"Face Mask","MASK STATUS",["7,553 valid","7,246 retained","3,528 / 3,718"],
          FIG/"mask/representative_samples.png",6.75)
    dcard(s,"CelebA","EYEGLASSES",["202,599 aligned","202,468 retained","10k balanced train"],
          FIG/"glasses/representative_samples.png",9.95); footer(s)
    # 5
    s=base(prs,"Data quality before model quality",5,True,"Data")
    steps=[("1","Archive","CRC + safe paths"),("2","Parse","labels + files"),
           ("3","Decode","corruption checks"),("4","Hash","SHA-256 duplicates"),
           ("5","Split","zero exact leakage")]
    for i,(n,a,b) in enumerate(steps):
        x=.5+i*2.55; circ(s,n,x+.67,1.45,.55,C)
        if i<4: arrow(s,x+1.25,1.73,x+2.42,1.73,M)
        txt(s,a,x,2.18,1.9,.25,15,W,True,PP_ALIGN.CENTER)
        txt(s,b,x,2.52,1.9,.3,10,M,align=PP_ALIGN.CENTER)
    card(s,"FER2013","594 removed","35,887 → 35,293",.6,3.55,3.8,R)
    card(s,"UTKFace","375 groups","4 invalid · 390 duplicates",4.75,3.55,3.8,Y)
    card(s,"Mask","269 groups","307 duplicate copies removed",8.9,3.55,3.8,G)
    rect(s,1.12,5.65,11.05,.82,N2)
    txt(s,"Official splits preserved where available · new splits use seed 42",
        1.35,5.9,10.6,.28,17,W,True,PP_ALIGN.CENTER)
    # 6
    s=base(prs,"Preprocessing is task-specific; augmentation is not",6,False,"Data")
    pic(s,FIG/"fer2013/sample_images.png",.55,1.2,4.1,1.9)
    pic(s,FIG/"mask/representative_samples.png",8.65,1.2,4.1,1.9)
    for i,(a,b) in enumerate([("ORIGINAL","dataset image"),("ALIGN","MTCNN landmarks"),
                              ("RESIZE","48 / 64 / 96"),("NORMALIZE","task transform")]):
        x=.6+i*3.02; rect(s,x,3.55,2.25,.92,P)
        txt(s,a,x,3.75,2.25,.2,11,B,True,PP_ALIGN.CENTER)
        txt(s,b,x,4.08,2.25,.2,11,N,True,PP_ALIGN.CENTER)
        if i<3: arrow(s,x+2.3,4.02,x+2.95,4.02,B)
    for x,a,w in [(1.0,"flip",1.25),(2.45,"rotation",1.45),(4.1,"translation",1.65),
                  (5.95,"scale",1.25),(7.4,"brightness / contrast",2.55)]: pill(s,a,x,5.02,w)
    rect(s,1.15,6.02,11,.65,N)
    txt(s,"TRAIN ONLY",1.45,6.22,1.35,.2,11,C,True)
    txt(s,"Validation and test transforms are deterministic — never augmented.",
        2.75,6.15,8.9,.28,16,W,True); footer(s)
    # 7
    s=base(prs,"Model development: controlled progression",7,True,"Models")
    ladder=[("01","Baseline CNN","reference",M),("02","+ Augmentation","FER ablation",B),
            ("03","Residual CNN","custom design",Y),("04","ResNet-18","ImageNet transfer",C),
            ("05","Select","validation only",G)]
    for i,(n,a,b,col) in enumerate(ladder):
        x=.72+i*2.48; y=4.7-i*.62; rect(s,x,y,2.02,1.2,N2)
        rect(s,x,y,2.02,.08,col,False); txt(s,n,x+.12,y+.18,.35,.2,10,col,True)
        txt(s,a,x+.12,y+.44,1.78,.25,14,W,True)
        txt(s,b,x+.12,y+.82,1.78,.18,9,M)
        if i<4: arrow(s,x+2.05,y+.58,x+2.42,y-.02,col)
    txt(s,"Test metrics reported only after model selection.",
        2.3,6.35,8.8,.35,18,W,True,PP_ALIGN.CENTER)
    # 8
    s=base(prs,"Architectures implemented in this repository",8,False,"Models")
    txt(s,"BASELINE CNN",.62,1.16,5.8,.25,13,B,True)
    for i,(a,b,col) in enumerate([("Input","1×48×48\nor RGB",B),("Conv blocks","32 → 64 → 128",C),
                                  ("Pooling","spatial reduction",Y),("Head","dropout + output",R)]):
        x=.58+i*1.48; rect(s,x,1.72,1.2,1.4,P); rect(s,x,1.72,1.2,.08,col,False)
        txt(s,a,x+.05,2.02,1.1,.2,12,N,True,PP_ALIGN.CENTER)
        txt(s,b,x+.06,2.38,1.08,.48,9,RGBColor(70,87,107),align=PP_ALIGN.CENTER)
        if i<3: arrow(s,x+1.22,2.42,x+1.42,2.42,B)
    txt(s,"RESNET-18 TRANSFER",6.85,1.16,5.8,.25,13,C,True)
    for i,(a,b) in enumerate([("Image","96 / 64 px"),("ImageNet","frozen backbone"),
                              ("Layer4","fine-tune 1e−4"),("Task head","7 / 2 / 1")]):
        x=6.82+i*1.48; rect(s,x,1.72,1.2,1.4,N)
        txt(s,a,x+.05,2.02,1.1,.2,12,W,True,PP_ALIGN.CENTER)
        txt(s,b,x+.06,2.38,1.08,.48,9,M,align=PP_ALIGN.CENTER)
        if i<3: arrow(s,x+1.22,2.42,x+1.42,2.42,C)
    specs=[("Emotion","gray→RGB · 96","7 logits",R),("Age","RGB · 96","σ×116",Y),
           ("Gender","RGB · 96","2 logits",B),("Mask","RGB · 96","2 logits",G),
           ("Glasses","RGB · 64","2 logits · τ=.87",C)]
    rect(s,.7,3.95,11.9,1.75,W,line=RGBColor(213,224,234))
    for i,(a,b,c,col) in enumerate(specs):
        x=.9+i*2.31; circ(s,a[0],x+.68,4.15,.48,col,12)
        txt(s,a,x,4.75,1.85,.22,12,N,True,PP_ALIGN.CENTER)
        txt(s,b,x,5.05,1.85,.18,9,B,align=PP_ALIGN.CENTER)
        txt(s,c,x,5.32,1.85,.18,9,RGBColor(85,101,119),align=PP_ALIGN.CENTER)
    txt(s,"Frozen backbone → train head → unfreeze layer4 at 10× lower LR",
        1.4,6.25,10.5,.32,17,N,True,PP_ALIGN.CENTER); footer(s)
    # 9
    s=base(prs,"Training and evaluation protocol",9,True,"Method")
    rect(s,.55,1.25,5.9,4.95,N2); txt(s,"TRAINING",.9,1.58,2,.25,13,C,True)
    bullets(s,["AdamW · weight decay 1e−4","Cosine learning-rate schedule",
               "Weighted CE when justified","Smooth L1 (β=5) for age",
               "Early stopping + checkpoints","Seed 42 · train-only augmentation"],
            .95,2.02,5,3.5,17,W)
    rect(s,6.82,1.25,5.95,4.95,W); txt(s,"EVALUATION",7.18,1.58,2,.25,13,B,True)
    for x,y,a,w in [(7.18,2.1,"Accuracy",1.25),(8.58,2.1,"F1",.8),
                    (9.53,2.1,"Balanced acc.",1.65),(11.33,2.1,"ROC-AUC",1.15),
                    (7.18,2.68,"PR-AUC",1.2),(8.53,2.68,"Confusion matrix",2.05)]: pill(s,a,x,y,w)
    txt(s,"AGE REGRESSION",7.18,3.55,2,.2,10,N,True)
    card(s,"MAE","mean |error|","lower is better",7.18,3.95,1.65,Y)
    card(s,"RMSE","large-error cost","lower is better",9.0,3.95,1.75,R)
    card(s,"R²","variance fit","higher is better",10.92,3.95,1.55,G)
    txt(s,"Checkpoint and threshold selection use validation — never test.",
        1.15,6.48,11,.35,17,W,True,PP_ALIGN.CENTER)
    # 10
    s=base(prs,"Held-out results across five tasks",10,True,"Results")
    card(s,"EMOTION · FER2013","48.00%","Macro-F1 .4050",.55,1.23,3.9,R)
    card(s,"GENDER LABEL · UTKFACE","86.91%","F1 .8641 · AUC .9471",4.72,1.23,3.9,B)
    card(s,"MASK","97.88%","F1 .9786 · AUC .9972",8.89,1.23,3.9,G)
    card(s,"AGE · UTKFACE","7.981 years","RMSE 11.077 · R² .6890",2.63,3.18,3.9,Y)
    card(s,"EYEGLASSES · CELEBA","94.17%","F1 .5350 · PR-AUC .5705",6.8,3.18,3.9,C)
    for x,h,v,col in [(.75,"Strongest","Mask",G),(4.05,"Most difficult","Emotion",R),
                      (7.25,"Metric caution","Glasses F1 ≠ accuracy",C)]:
        txt(s,h,x,5.35,2.8,.2,10,col,True); txt(s,v,x,5.68,4,.3,19,W,True)
    txt(s,"Different datasets → not a cross-task leaderboard",.75,6.58,11.8,.25,13,M,
        align=PP_ALIGN.RIGHT)
    # 11
    s=base(prs,"Baseline vs transfer learning",11,False,"Results")
    bars(s,"Gender",["Accuracy","F1"],[.7430,.7706],[.8691,.8641],.5,1.2,3.7,2.25)
    bars(s,"Mask",["Accuracy","F1","AUC"],[.9098,.9058,.9689],[.9788,.9786,.9972],
         4.55,1.2,4.1,2.25)
    bars(s,"Eyeglasses",["Accuracy","+ F1","AUC"],[.9386,.5185,.9074],[.9417,.5350,.9123],
         8.95,1.2,3.85,2.25)
    txt(s,"AGE — MAE (LOWER IS BETTER)",1.0,4.12,4.3,.22,13,B,True)
    rect(s,1.15,4.75,4.7,.5,M); rect(s,1.15,5.55,3.2,.5,C)
    txt(s,"Baseline  11.720",1.3,4.86,3.4,.22,12,N,True)
    txt(s,"ResNet-18  7.981",1.3,5.66,3.1,.22,12,N,True)
    rect(s,7.15,4.25,4.9,1.65,N)
    txt(s,"THE PATTERN",7.5,4.56,1.7,.2,11,C,True)
    txt(s,"Pretrained features won\nunder limited compute.",7.5,4.9,4.1,.7,20,W,True)
    footer(s)
    # 12
    s=base(prs,"Emotion: the hardest task",12,False,"Analysis")
    pic(s,FIG/"emotion/resnet18_transfer_confusion_matrix_normalized.png",.42,1.12,4.4,4.82)
    pic(s,FIG/"emotion/resnet18_transfer_per_class_f1.png",4.85,1.25,4.25,2.35)
    pic(s,FIG/"emotion/resnet18_transfer_macro_f1.png",4.85,3.72,4.25,2.18)
    rect(s,9.42,1.2,3.38,4.72,N)
    txt(s,"48.00%",9.75,1.65,2.72,.5,34,W,True,PP_ALIGN.CENTER)
    txt(s,"accuracy",9.75,2.2,2.72,.2,11,M,align=PP_ALIGN.CENTER)
    txt(s,"0.4050",9.75,2.75,2.72,.45,29,C,True,PP_ALIGN.CENTER)
    txt(s,"macro-F1",9.75,3.25,2.72,.2,11,M,align=PP_ALIGN.CENTER)
    bullets(s,["48×48 grayscale","ambiguous expressions","overlapping labels",
               "limited CPU budget"],9.72,3.72,2.75,1.65,12,W)
    txt(s,"ResNet-18: strongest validation macro-F1 tested",
        1,6.35,11.2,.3,17,N,True,PP_ALIGN.CENTER); footer(s)
    # 13
    s=base(prs,"Mask is separable; eyeglasses is imbalanced",13,False,"Analysis")
    pic(s,FIG/"mask/mask_resnet18_normalized_confusion_matrix.png",.35,1.15,3.45,3.2)
    pic(s,FIG/"mask/mask_resnet18_roc_curve.png",3.85,1.15,3.45,3.2)
    pic(s,FIG/"glasses/glasses_resnet18_subset_precision_recall_curve.png",7.45,1.15,3.25,3.2)
    pic(s,FIG/"glasses/class_percentages.png",10.65,1.58,2.1,2.3)
    rect(s,.62,4.58,5.9,1.42,N); txt(s,"MASK",.92,4.87,1,.2,11,G,True)
    txt(s,"97.88% · ROC-AUC .9972",1.8,4.8,4.3,.32,20,W,True)
    txt(s,"Selected matrix: only 2 false negatives.",.92,5.35,5.2,.22,11,M)
    rect(s,6.78,4.58,5.9,1.42,N); txt(s,"GLASSES",7.08,4.87,1.2,.2,11,C,True)
    txt(s,"F1 .5350 · PR-AUC .5705",8.15,4.8,4.1,.32,18,W,True)
    txt(s,"Validation-selected threshold τ = 0.870.",7.08,5.35,5.2,.22,11,M); footer(s)
    # 14
    s=base(prs,"Grad-CAM: where did the model look?",14,True,"Explainability")
    cams=[("Emotion",FIG/"emotion/resnet18_transfer_gradcam.png",R),
          ("Gender label",FIG/"age_gender/gender_resnet18_gradcam.png",B),
          ("Mask",FIG/"mask/mask_resnet18_gradcam_with_mask.png",G),
          ("Eyeglasses",FIG/"glasses/glasses_resnet18_subset_gradcam_glasses.png",C)]
    for i,(a,p,col) in enumerate(cams):
        x=.42+i*3.2; rect(s,x,1.2,2.9,4.58,N2); rect(s,x,1.2,2.9,.08,col,False)
        pic(s,p,x+.12,1.52,2.66,3.4); txt(s,a,x+.12,5.13,2.66,.25,14,W,True,PP_ALIGN.CENTER)
    txt(s,"Qualitative localization — not proof of causality, correctness, or fairness.",
        .8,6.32,11.7,.4,17,W,True,PP_ALIGN.CENTER)
    # 15
    s=base(prs,"Final application: one image, multiple faces",15,False,"Demo")
    shot=FIG/"final/streamlit_overview.png"
    if shot.exists(): pic(s,shot,.5,1.18,8.25,5.0)
    else:
        rect(s,.5,1.18,8.25,5.0,P,line=RGBColor(192,207,222))
        txt(s,"STREAMLIT SCREENSHOT PLACEHOLDER",1.1,2.05,7.05,.35,19,B,True,PP_ALIGN.CENTER)
        txt(s,"Upload a licensed multi-face image and capture\nannotated output + result cards",
            1.1,2.68,7.05,.75,14,RGBColor(75,94,115),align=PP_ALIGN.CENTER)
        txt(s,"reports/figures/final/streamlit_overview.png",
            1.1,3.7,7.05,.3,13,N,True,PP_ALIGN.CENTER)
        pic(s,ROOT/"reports/inference/cli_smoke_annotated.png",6.85,4.3,1.4,1.5)
    rect(s,9.0,1.18,3.75,5.0,N)
    txt(s,"LIVE FLOW · 2 MIN",9.32,1.55,2.9,.25,11,C,True)
    bullets(s,["Upload / camera frame","Detect + align faces","Run five cached models",
               "Inspect confidence","Download annotation"],9.28,2.05,3,2.95,15,W)
    txt(s,"Backup: captured screenshots",9.32,5.48,2.9,.25,11,M,True); footer(s)
    # 16
    s=base(prs,"Responsible interpretation and next steps",16,False,"Reflection")
    cols=[("LIMITATIONS",R,["label noise + domain shift","emotion ambiguity","limited CPU budget",
                            "five-model latency"]),
          ("ETHICS",Y,["outputs are estimates","binary source labels","privacy + consent",
                       "no high-stakes use"]),
          ("FUTURE",C,["better emotion data","calibrated uncertainty","subgroup evaluation",
                       "compression + video"])]
    for i,(h,col,it) in enumerate(cols):
        x=.55+i*4.25; rect(s,x,1.32,3.85,4.92,W,line=RGBColor(214,225,235))
        rect(s,x,1.32,3.85,.1,col,False); txt(s,h,x+.25,1.75,3.35,.3,15,col,True,PP_ALIGN.CENTER)
        bullets(s,it,x+.4,2.4,3.05,2.9,17,N)
    txt(s,"Emotion ≠ inner state · Age ≠ exact measurement · Label ≠ identity",
        1,6.52,11.3,.32,16,N,True,PP_ALIGN.CENTER); footer(s)
    # 17
    s=base(prs,num=17,dark=True)
    txt(s,"What we delivered",.75,.65,5.5,.5,31,W,True)
    for i,(n,a,b,col) in enumerate([("01","Four datasets","validated · cleaned · deduplicated",R),
        ("02","Five tasks","baseline + transfer experiments",C),
        ("03","One application","multi-face inference + explainability",G)]):
        y=1.55+i*1.36; circ(s,n,.82,y,.68,col,12)
        txt(s,a,1.78,y+.02,3.3,.32,22,W,True); txt(s,b,1.78,y+.43,4.8,.25,13,M)
    pic(s,FIG/"emotion/resnet18_transfer_gradcam.png",7.05,.68,5.7,4.25)
    rect(s,6.82,5.22,5.98,1.28,C); txt(s,"Thank you — Questions?",
        7.05,5.56,5.5,.42,28,N,True,PP_ALIGN.CENTER)
    txt(s,"Evidence-driven deep learning from data to deployment",1,6.52,5.5,.25,13,M)
    # 18 appendix datasets
    s=base(prs,"Appendix A · Dataset splits and integrity",18,False,"Appendix")
    headers=["Dataset","Train / val / test","Excluded","Leakage"]
    xs=[.65,3.0,7.15,10.0]; ws=[2.25,3.95,2.65,2.5]
    rows=[("FER2013","28,709 / 3,309 / 3,275","594","0"),
          ("UTKFace","16,319 / 3,497 / 3,498","390 + 4 invalid","0"),
          ("Mask","5,072 / 1,087 / 1,087","307","0"),
          ("CelebA","162,687 / 19,839 / 19,942","131","0")]
    for j,h in enumerate(headers): rect(s,xs[j],1.35,ws[j],.62,N); txt(s,h,xs[j],1.53,ws[j],.22,12,W,True,PP_ALIGN.CENTER)
    for i,row in enumerate(rows):
        for j,v in enumerate(row):
            rect(s,xs[j],2.12+i*.82,ws[j],.65,P if i%2==0 else W)
            txt(s,v,xs[j]+.05,2.31+i*.82,ws[j]-.1,.22,12,N,j==0,PP_ALIGN.CENTER)
    pic(s,FIG/"fer2013/duplicate_analysis.png",1.1,5.6,5,1.1)
    pic(s,FIG/"glasses/duplicate_analysis.png",7.2,5.6,5,1.1); footer(s)
    # 19 appendix params
    s=base(prs,"Appendix B · Key hyperparameters",19,True,"Appendix")
    vals=[("Optimizer","AdamW"),("Seed","42"),("Weight decay","1×10⁻⁴"),("Head LR","1×10⁻³"),
          ("Layer4 LR","1×10⁻⁴"),("Dropout","0.30"),("Scheduler","Cosine"),("Workers","0 · CPU")]
    for i,(a,b) in enumerate(vals):
        x=.72+(i%4)*3.15; y=1.45+(i//4)*1.5
        rect(s,x,y,2.75,1.08,N2); txt(s,a,x+.18,y+.18,2.4,.2,10,M,True)
        txt(s,b,x+.18,y+.52,2.4,.28,17,W,True)
    rect(s,.75,4.75,11.8,1.05,N2); txt(s,"SELECTION",1.05,5.03,1.3,.2,11,C,True)
    txt(s,"Emotion: macro-F1 · Binary: F1 · Age: min MAE · Glasses τ: val F1",
        2.35,4.96,9.6,.3,17,W,True)
    # 20 appendix validation
    s=base(prs,"Appendix C · Repository validation",20,False,"Appendix")
    card(s,"PYTEST","33 passed","dataset · model · smoke",.65,1.32,3.7,G)
    card(s,"IMPORTS","40 + 18","package modules + scripts",4.82,1.32,3.7,B)
    card(s,"DEPENDENCIES","pip check ✓","no broken requirements",8.98,1.32,3.7,C)
    bullets(s,["Model shapes and class counts","Archive parsing and class mapping",
               "Split reproducibility and leakage prevention","Loss and threshold construction",
               "Training and inference smoke tests"],1.0,3.35,6.4,2.8,17,N)
    rect(s,8.1,3.42,4.05,2.35,N); txt(s,"REPRODUCIBLE",8.45,3.8,3.35,.25,12,C,True,PP_ALIGN.CENTER)
    txt(s,"YAML configs\npersisted splits\nbest + last checkpoints\nJSON metrics",
        8.45,4.25,3.35,1.2,17,W,True,PP_ALIGN.CENTER); footer(s)
    # 21 appendix Q&A
    s=base(prs,"Appendix D · Likely technical questions",21,True,"Appendix")
    qs=[("Why separate models?","No dataset has all five trustworthy labels."),
        ("Why macro-F1?","FER2013 is imbalanced; every class counts equally."),
        ("Why τ = 0.870?","Selected on validation F1 under natural prevalence."),
        ("Why ResNet-18?","Compact transfer backbone for CPU-constrained training."),
        ("Is gender identity inferred?","No. It reproduces a binary source label."),
        ("Does Grad-CAM prove fairness?","No. It is qualitative localization only.")]
    for i,(q,a) in enumerate(qs):
        x=.58+(i%2)*6.35; y=1.22+(i//2)*1.7
        rect(s,x,y,5.9,1.35,N2); txt(s,q,x+.22,y+.18,5.45,.25,14,C,True)
        txt(s,a,x+.22,y+.6,5.45,.42,12,W)
    txt(s,"Keep answers evidence-based, concise, and within project scope.",
        1.1,6.48,11.2,.3,16,M,True,PP_ALIGN.CENTER)
    OUT.parent.mkdir(parents=True,exist_ok=True); prs.save(OUT)
    print(f"Created {OUT} with {len(prs.slides)} slides")


if __name__ == "__main__":
    build()
