"""Compare saved wrist images or one explicitly requested local MJPEG frame.

Example: python -m scripts.compare_wrist_reference --image frame.jpg
         --reference hover-wrist.jpg --out wrist-comparison.json
No robot imports, robot connection, motion target, or movement command.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2

from arm_lab.wrist_features import compare_wrist_images, measure_wrist_cube


def _read(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot decode image: {path}')
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path)
    source.add_argument('--url', help='Explicit existing localhost HTTP MJPEG stream, one frame only')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--roi', nargs=4, type=int, metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f'Refusing to overwrite {args.out}')
    if args.image:
        image = _read(args.image)
        provenance = {'image': str(args.image.resolve()), 'sha256': hashlib.sha256(args.image.read_bytes()).hexdigest()}
    else:
        from arm_lab.real_vision import CameraSource
        camera = CameraSource(mjpeg_url=args.url, timeout_s=2.)
        try:
            frame = camera.read()
            image = frame.bgr
            provenance = {'source_id': frame.source_id, 'received_at': frame.received_at,
                          'timestamp_kind': 'host receipt, not exposure'}
        finally:
            camera.close()
    if args.reference:
        result = compare_wrist_images(image, _read(args.reference), workspace_roi=args.roi)
        result['reference_source'] = {'image': str(args.reference.resolve()), 'sha256': hashlib.sha256(args.reference.read_bytes()).hexdigest()}
    else:
        result = measure_wrist_cube(image, workspace_roi=args.roi)
    result['source'] = provenance
    result['robot_accessed'] = False
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    summary = result['comparison'] if 'comparison' in result else {'status': result['status'], 'feature': result['feature']}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
