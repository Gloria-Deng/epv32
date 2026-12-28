from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'review_with_second'/'proposed_box_check'; OUT.mkdir(exist_ok=True)
font=ImageFont.load_default(size=18)
proposed={
'day15_N08003_0000':[(410,330,475,392),(495,382,552,422),(557,428,610,462),(642,468,694,503),(747,523,793,556),(840,572,890,608)],
'day15_N08003_2000':[(390,315,470,392),(495,382,552,422),(555,425,612,462),(638,468,695,505),(742,525,793,558),(832,575,888,612)],
'day15_N09001_2000':[(174,512,234,570)],
}
for image_id,boxes in proposed.items():
    im=Image.open(ROOT/'raw_frames'/f'{image_id}.jpg').convert('RGB')
    sheet=Image.new('RGB',(900,((len(boxes)+2)//3)*300),(10,10,10)); d=ImageDraw.Draw(sheet)
    for i,b in enumerate(boxes):
        x1,y1,x2,y2=b; pad=30
        box=(max(0,x1-pad),max(0,y1-pad),min(1280,x2+pad),min(720,y2+pad))
        crop=im.crop(box).resize((290,260))
        px=(i%3)*300+5; py=(i//3)*300+30
        sheet.paste(crop,(px,py))
        sx=290/(box[2]-box[0]); sy=260/(box[3]-box[1])
        d.rectangle((px+(x1-box[0])*sx,py+(y1-box[1])*sy,px+(x2-box[0])*sx,py+(y2-box[1])*sy),outline=(255,210,0),width=2)
        d.text((px,py-22),f'{image_id} proposed {b}',fill='white',font=font)
    sheet.save(OUT/f'{image_id}_proposed.jpg',quality=95)
print('done')
