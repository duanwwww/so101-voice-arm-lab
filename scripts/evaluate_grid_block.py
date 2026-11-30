"""Same-height blue-block calibration with four known placements and a held-out fifth."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from arm_lab.vision import COLOR_RANGES
from scripts.evaluate_grid_plane import cross, project


def register_paper(reference, current, plane, box):
    """Re-observe labelled paper lines in this frame, using optical flow only as a seed."""
    rows=plane['fit_crossings_frame0']+plane['frames'][0]['checks']
    grid=np.float32([r['grid'] for r in rows])
    ref_uv=np.float32([r['pixel'] for r in rows]).reshape(-1,1,2)
    gray=cv2.cvtColor(current,cv2.COLOR_BGR2GRAY)
    near,ok,_=cv2.calcOpticalFlowPyrLK(reference,gray,ref_uv,None,winSize=(19,19),maxLevel=2)
    back,ok_back,_=cv2.calcOpticalFlowPyrLK(gray,reference,near,None,winSize=(19,19),maxLevel=2)
    usable=(ok.ravel()>0)&(ok_back.ravel()>0)&(np.linalg.norm((back-ref_uv)[:,0],axis=1)<.8)
    mask=np.zeros_like(gray)
    x,y,w,h=box
    mask[max(0,y-2):y+h+2,max(0,x-2):x+w+2]=1
    fit=[];check=[]
    for i in np.flatnonzero(usable):
        seed=near[i,0]
        if np.linalg.norm(seed-ref_uv[i,0])>12:
            continue
        point=cross(gray,seed,mask)
        if point is not None:
            (fit if i<len(plane['fit_crossings_frame0']) else check).append(
                (point,grid[i]))
    if min(len(fit),len(check))>=7:
        H,_=cv2.findHomography(
            np.array([r[0] for r in fit]),np.array([r[1] for r in fit]),0)
        if H is None:
            raise ValueError('Placement grid homography could not be fitted')
        check_err=np.linalg.norm(
            project([r[0] for r in check],H)-[r[1] for r in check],axis=1)
        if np.max(check_err)>.08:
            raise ValueError('Placement grid has moved or tracking is ambiguous')
        return H,{'checks':len(check),'max_error_grid':float(check_err.max()),
                  'mode':'strict_labelled_crossings'}

    # A DirectShow reconnect can alter crop/rotation enough that every
    # labelled point leaves the original 12 px optical-flow identity band.
    # Blindly widening that band is unsafe on a periodic grid.  Use the unique
    # hand-drawn marker on the paper's right side for one affine ECC seed, then
    # retain the original labelled-crossing fit and independent check gates.
    frame_h,frame_w=reference.shape
    roi=np.zeros_like(reference,np.uint8)
    roi[round(.083*frame_h):round(.875*frame_h),
        round(.578*frame_w):round(.906*frame_w)]=255
    warp=np.eye(2,3,dtype=np.float32)
    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,300,1e-6)
    try:
        correlation,warp=cv2.findTransformECC(
            reference,gray,warp,cv2.MOTION_AFFINE,criteria,
            inputMask=roi,gaussFiltSize=5)
    except cv2.error as exc:
        raise ValueError('ECC paper registration failed') from exc
    affine=warp[:,:2].astype(float)
    singular=np.linalg.svd(affine,compute_uv=False)
    if (correlation<.98 or np.linalg.det(affine)<=0 or
            np.any(singular<.94) or np.any(singular>1.08)):
        raise ValueError('ECC paper registration failed geometry checks')
    seed_h=np.vstack([warp,[0.,0.,1.]])
    seeds=project(ref_uv[:,0],seed_h)

    adjacent=[]
    for i in range(len(grid)):
        for j in range(i+1,len(grid)):
            delta=np.abs(grid[i]-grid[j])
            if (np.isclose(delta.sum(),1.) and
                    (np.isclose(delta[0],0.) or np.isclose(delta[1],0.))):
                adjacent.append(float(np.linalg.norm(ref_uv[i,0]-ref_uv[j,0])))
    if not adjacent:
        raise ValueError('Labelled grid has no adjacent pitch reference')
    minimum_pitch=min(adjacent)
    maximum_shift=float(np.linalg.norm(seeds-ref_uv[:,0],axis=1).max())
    if maximum_shift>=.85*minimum_pitch:
        raise ValueError('ECC shift approaches one grid pitch')

    fit=[];check=[]
    for i,seed in enumerate(seeds):
        u,v=seed
        if not (16<=u<frame_w-16 and 16<=v<frame_h-16):
            continue
        point=cross(gray,seed,mask)
        if point is not None:
            (fit if i<len(plane['fit_crossings_frame0']) else check).append(
                (point,grid[i]))
    if min(len(fit),len(check))<7:
        raise ValueError('Insufficient registration points after ECC fallback')
    H,_=cv2.findHomography(
        np.array([r[0] for r in fit]),np.array([r[1] for r in fit]),0)
    if H is None:
        raise ValueError('ECC-seeded grid homography could not be fitted')
    check_err=np.linalg.norm(
        project([r[0] for r in check],H)-[r[1] for r in check],axis=1)
    if np.max(check_err)>.08:
        raise ValueError('Placement grid has moved or tracking is ambiguous')
    return H,{'mode':'ecc_affine_fallback',
              'correlation':float(correlation),'fit':len(fit),
              'checks':len(check),'max_error_grid':float(check_err.max()),
              'affine_reference_to_current':warp.tolist(),
              'maximum_seed_shift_px':maximum_shift,
              'minimum_grid_pitch_px':float(minimum_pitch)}


def top_center(image, box):
    x,y,w,h=box
    patch=image[y:y+h,x:x+w]
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    lower,upper=COLOR_RANGES['blue'][0]
    blue=cv2.inRange(hsv,lower,upper)>0
    v=hsv[:,:,2]
    if blue.sum()<60:
        raise ValueError('Blue region too small')
    threshold,_=cv2.threshold(v[blue].reshape(-1,1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    upper_face=(blue & (v>threshold)).astype(np.uint8)
    contours,_=cv2.findContours(upper_face,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('No bright face')
    face=max(contours,key=cv2.contourArea)
    area=cv2.contourArea(face)
    m=cv2.moments(face)
    if not (0.18*w*h<area<0.82*w*h and m['m00']>0):
        raise ValueError('Ambiguous top-face size')
    center=np.array([m['m10'],m['m01']])/m['m00']
    if center[1]>=h/2 or np.ptp(v[blue])<16:
        raise ValueError('Top face requires visual review')
    return (center+[x,y]).tolist(),(face+np.array([[[x,y]]],np.int32))


def evaluate(folder, picks):
    plane=json.loads((folder/'paper-result.json').read_text())
    events={r['image']:r for r in (json.loads(s) for s in (folder/'placements/events.jsonl').read_text().splitlines())}
    confirmed={}
    for file in folder.glob('confirmed-*.json'):
        observation=json.loads(file.read_text())
        confirmed[observation['image']]=observation
        events[observation['image']]=observation
    labels=['A','B','C','D','E']
    if set(picks)!=set(labels) or len(set(picks.values()))!=5:
        raise ValueError('Need five different reviewed placements')
    pitch=np.array(plane['pitch_xy_mm_assumed'])
    pts,raw_pts,des,tiles,registration=[],[],[],[],{}
    reference=cv2.imread(str(folder/'fixed-00.jpg'),cv2.IMREAD_GRAYSCALE)
    reference_to_grid=np.array(plane['pixel_to_grid'])
    for label in labels:
        row=events[picks[label]]
        image=cv2.imread(str(folder/'placements'/row['image']))
        point,outline=top_center(image,row['box'])
        local,check=register_paper(reference,image,plane,row['box'])
        registration[label]=check
        raw_pts.append(point)
        # Register the image to the same paper view before comparing the elevated
        # feature. The held-out placement also tests residual height parallax.
        pts.append(project([point],np.linalg.inv(reference_to_grid)@local)[0])
        actual=confirmed.get(row['image'])
        if actual and actual['candidate_target']!=label:
            raise ValueError('Reviewed placement label differs from the chosen image')
        grid=actual['nominal_grid'] if actual else plane['lettered_targets_grid'][label]
        des.append(np.array(grid)*pitch)
        marked=image.copy()
        cv2.polylines(marked,[outline],True,(100,255,80),1)
        cv2.drawMarker(marked,tuple(np.rint(point).astype(int)),(0,0,255),cv2.MARKER_CROSS,5,1)
        u,v=map(round,point)
        tile=cv2.resize(marked[v-40:v+40,u-40:u+40],(192,192),interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile,label,(6,22),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),2)
        tiles.append(tile)
    pts=np.array(pts);des=np.array(des)
    H,_=cv2.findHomography(pts[:4],des[:4],0)
    if H is None or not cv2.isContourConvex(np.float32(pts[:4])) or cv2.pointPolygonTest(np.float32(pts[:4]),tuple(pts[4]),False)<0:
        raise ValueError('Invalid calibration footprint')
    pred=project(pts,H)
    naive=project(pts,np.array(plane['pixel_to_grid']))*pitch
    report={'scope':'paper-local scale from operator estimate; same blue cube/local view only',
            'scale_measured':False,'source_images':picks,'raw_top_center_pixels':dict(zip(labels,raw_pts)),
            'registered_top_center_pixels':dict(zip(labels,pts.tolist())), 'frame_registration':registration,
            'nominal_target_xy_mm':dict(zip(labels,des.tolist())),
            'direct_paper_map_bias_xy_mm':dict(zip(labels,(naive-des).tolist())),
            'registered_top_pixel_to_paper_local_mm':H.tolist(),'heldout_E_xy_mm':pred[4].tolist(),
            'heldout_E_error_mm':float(np.linalg.norm(pred[4]-des[4])),
            'heldout_E_direct_paper_error_mm':float(np.linalg.norm(naive[4]-des[4])),
            'placement_error_included':True,'robot_base_registered':False}
    lock=folder/'four-point-fit-before-E.json'
    burst_file=folder/'E-burst.json'
    if lock.exists() and burst_file.exists():
        frozen=np.array(json.loads(lock.read_text())['registered_top_pixel_to_paper_local_mm'])
        burst=json.loads(burst_file.read_text())
        if (not np.allclose(frozen,H,atol=1e-9,rtol=0) or burst['image']!=picks['E']
                or not np.allclose(burst['rows'][0]['predicted_mm'],pred[4],atol=1e-9,rtol=0)):
            raise ValueError('Held-out burst does not match the locked fit and reviewed E image')
        metrics={'fixed_fit_verified':True,'fit_placements':4,'independent_test_placements':1,
                 'frames_of_test_placement':len(burst['rows'])}
        for key in ('predicted_mm','uncorrected_mm'):
            values=np.array([r[key] for r in burst['rows']])
            distances=np.linalg.norm(values,axis=1)
            metrics[key]={'mean_xy':values.mean(axis=0).tolist(),'mean_distance':float(distances.mean()),
                          'minimum':float(distances.min()),'maximum':float(distances.max())}
        report['heldout_burst']=metrics
    cv2.imwrite(str(folder/'blue-top-review.jpg'),np.hstack(tiles))
    (folder/'block-result.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('picks',type=Path,help='JSON mapping A to E to visually reviewed PNG filenames')
    args=parser.parse_args()
    print(json.dumps(evaluate(args.folder,json.loads(args.picks.read_text())),indent=2))
