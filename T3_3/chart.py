from pathlib import Path
import csv
import cv2 as cv
import numpy as np

def draw_chart():
    out = Path(__file__).parent
    with (out/"confusion_enhanced.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ?"
    counts = np.array([[int(row[c]) for c in chars] for row in rows])
    canvas = np.full((1056, 1072, 3), (38,29,20), np.uint8)

    def text(s,x,y,color=(240,245,248),size=0.52,weight=1,center=True):
        if center:
            x -= cv.getTextSize(s,0,size,weight)[0][0]//2
        cv.putText(canvas,s,(x,y),0,size,color,weight,cv.LINE_AA)

    text("T3.3   /   Letter confusion matrix", 36, 43, (145,235,185), 0.90, 2, False)
    text(f"{counts.sum()} cells   /   Rows = true letters     Columns = predictions     ? = unread",36,80,
         size=0.69,center=False)
    step = 35
    for c, label in enumerate(chars):
        text(label, 100+c*step+17, 123, size=0.58, weight=2)
    for r, values in enumerate(counts):
        y = 134 + r*step
        text(chars[r], 66, y+23, size=0.58, weight=2)
        for c, count in enumerate(values):
            x = 100 + c*step
            if count:
                base = np.array((135,222,160) if c==r else (70,165,250) if c!=26 else (226,177,130))
                strength = min(1, 0.15 + 1.3*np.sqrt(count/max(1,values.sum())))
                color = (base*strength + np.array([55,43,31])*(1-strength)).astype(int).tolist()
                cv.rectangle(canvas,(x,y),(x+32,y+32),color,-1)
                ink = (38,29,20) if strength > 0.70 else (240,245,248)
                text(str(count),x+16,y+22,ink,0.45,1)
            else:
                cv.rectangle(canvas,(x,y),(x+32,y+32),(50,40,30),-1)
    ok, data = cv.imencode(".png",canvas)
    if not ok:
        raise OSError("Cannot write matrix")
    data.tofile(out/"Confusion_Matrix.png")


if __name__ == "__main__":
    draw_chart()
