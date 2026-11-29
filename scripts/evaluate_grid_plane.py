"""Evaluate a photographed ruled-paper patch. All output coordinates are paper-local."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def project(points, matrix):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, matrix).reshape(-1, 2)


def line_center(profile, guess):
    # Estimate a dark grid-line centre from a short one-dimensional cross-section.
    indices = np.arange(round(guess) - 5, round(guess) + 6)
    dark = np.percentile(profile[indices], 85) - profile[indices]
    best = int(np.argmax(dark))
    if dark[best] < 8 or best in (0, len(indices) - 1):
        return None
    local = slice(best-1, best+2)
    return float(np.average(indices[local], weights=np.maximum(dark[local], 0.01)))


def cross(gray, seed, blue_mask):
    u, v = seed
    # Sample both line arms away from the crossing. Two-sided fits also reject
    # occluded crossings without substituting the predicted position.
    axes = []
    for image, mask, along, across in ((gray, blue_mask, v, u), (gray.T, blue_mask.T, u, v)):
        observations = []
        for d in (-10,-8,-6,6,8,10):
            row = round(along) + d
            col = round(across)
            if np.any(mask[row, col-4:col+5]):
                continue
            center = line_center(image[row], across)
            if center is not None:
                observations.append((row, center))
        if len(observations) < 4 or min(p[0] for p in observations) >= along or max(p[0] for p in observations) <= along:
            return None
        rows, cols = np.array(observations).T
        slope, intercept = np.polyfit(rows, cols, 1)
        if np.max(np.abs(cols - (slope*rows+intercept))) > 1.4:
            return None
        axes.append((slope, intercept))
    (a, b), (c, d) = axes
    x = (a*d+b)/(1-a*c)
    return [float(x), float(c*x+d)]


def stats(values):
    a = np.asarray(values, dtype=float)
    return dict(count=len(a), rms=float(np.sqrt(np.mean(a*a))), maximum=float(a.max()))


def evaluate(folder, layout, pitch):
    coords = [(i,j) for j in range(-2,4) for i in range(-2,4)]
    corners = [(-2,-2),(3,-2),(-2,3),(3,3)]
    seed_matrix = cv2.getPerspectiveTransform(np.float32(corners), np.float32(layout['corner_seeds_px']))
    seeds = project(coords, seed_matrix)
    train = {p for p in coords if (sum(p) % 2 == 0) or p in corners}
    captures = json.loads((folder/'capture.json').read_text())
    results, errors, baseline = [], [], {}
    for k, cap in enumerate(captures):
        img = cv2.imread(str(folder/cap['file']))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(gray)
        for candidate in cap['blue']:
            x,y,w,h = candidate['box']
            mask[max(0,y-1):y+h+1,max(0,x-1):x+w+1] = 1
        found = {p:xy for p, seed in zip(coords,seeds) if (xy:=cross(gray,seed,mask)) is not None}
        if k == 0:
            baseline = found
            fit = sorted(train.intersection(found))
            if not set(corners).issubset(fit):
                raise ValueError('Unobservable outer registration corner')
            matrix,_ = cv2.findHomography(np.array([found[p] for p in fit]), np.float64(fit), method=0)
        held = sorted(set(found)-train)
        if len(held)<6:
            raise ValueError('Too few independent check crossings')
        diffs = (project([found[p] for p in held],matrix) - np.array(held))*pitch
        err = np.linalg.norm(diffs,axis=1)
        errors.extend(err.tolist())
        results.append({'file':cap['file'], 'checks':[{ 'grid':p,'pixel':found[p], 'error_mm':float(e)} for p,e in zip(held,err)],
                        'missing':[p for p in coords if p not in found], 'check_nominal_mm':stats(err),
                        'max_shift_from_first_px':max(np.linalg.norm(np.subtract(found[p],baseline[p])) for p in found.keys() & baseline.keys())})
    # Annotate the reviewed first frame. Lettered targets are for a subsequent
    # same-height cube trial; they are not observations of actual placements.
    img=cv2.imread(str(folder/captures[0]['file']))
    marks={'A':(-1,-1),'B':(1,-1),'C':(1,1),'D':(-1,1),'E':(0,0)}
    for p, pixel in baseline.items():
        xy=tuple(np.rint(pixel).astype(int))
        cv2.circle(img,xy,3,(30,185,30) if p in train else (0,125,255),1,cv2.LINE_AA)
    for name,p in marks.items():
        xy=tuple(np.rint(project([p],np.linalg.inv(matrix))[0]).astype(int))
        cv2.circle(img,xy,5,(200,0,200),1,cv2.LINE_AA)
        cv2.putText(img,name,(xy[0]+5,xy[1]-4),cv2.FONT_HERSHEY_SIMPLEX,.45,(130,0,130),1,cv2.LINE_AA)
    cv2.imwrite(str(folder/'grid-review.jpg'),img)
    return {'plane':'paper only','frame_axes':'E = (0,0); +X towards image right, +Y towards bottom',
            'pitch_xy_mm_assumed':pitch.tolist(),'scale_measured':False, 'pixel_to_grid':matrix.tolist(),
            'fit_crossings_frame0':[{'grid':p,'pixel':baseline[p]} for p in fit], 'frames':results,
            'pooled_check_nominal_mm':stats(errors),'lettered_targets_grid':marks,
            'usable_as_robot_base_transform':False,'block_top_calibrated':False}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    args=cli.parse_args()
    layout=json.loads((args.folder/'layout.json').read_text())
    result=evaluate(args.folder,layout,np.array(layout['pitch_xy_mm_assumed'],dtype=float))
    (args.folder/'paper-result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'fit':len(result['fit_crossings_frame0']),'first':result['frames'][0]['check_nominal_mm'],
                      'missing':result['frames'][0]['missing'],'all':result['pooled_check_nominal_mm'],
                      'max_shift_px':max(frame['max_shift_from_first_px'] for frame in result['frames'])}))
