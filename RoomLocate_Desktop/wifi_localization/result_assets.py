"""Bounded local previews for independent batch queries."""
import re
from PIL import Image,ImageDraw

RESULT_FILES={'query.jpg','pose.json','localized_room.glb','localization.html','inliers.jpg','evaluation.json','evaluation.csv'}


def valid_result_name(name):
    return name in RESULT_FILES or bool(re.fullmatch(r'frames/[0-9]{6}/(?:(?:query|thumb|inliers)\.jpg|pose\.json)',name))


def save_frame_images(output,index,rgb,inliers=()):
    folder=output/'frames'/f'{index:06d}';folder.mkdir(parents=True,exist_ok=True)
    image=Image.fromarray(rgb)
    # Preview sizes are bounded; solver pixels and calibration stay untouched.
    preview=image.copy();preview.thumbnail((1280,1280));preview.save(folder/'query.jpg',quality=88)
    thumbnail=image.copy();thumbnail.thumbnail((160,120));thumbnail.save(folder/'thumb.jpg',quality=80)
    if len(inliers):
        draw=ImageDraw.Draw(image)
        for x,y in inliers:draw.ellipse((x-3,y-3,x+3,y+3),outline='#22c55e',width=2)
        image.thumbnail((1280,1280));image.save(folder/'inliers.jpg',quality=88)
    return dict(preview=f'frames/{index:06d}/query.jpg',thumbnail=f'frames/{index:06d}/thumb.jpg',
                **(dict(inliers=f'frames/{index:06d}/inliers.jpg') if len(inliers) else {}))
