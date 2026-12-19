"""Extra image attempts before the first prediction. No robot or camera commands."""
import time

import cv2
import numpy as np

from track1.front_cube import FrontCubeLocator


def startup_samples(read, controller, task, ctx):
    # The console also polls once before opening the followers. Retry only
    # that initial poll. During execution, feed loss must interrupt the loop.
    if ctx.get('initial_poll'):
        return read(controller,task)
    ctx['initial_poll'] = True
    for attempt in range(4):
        try:
            return read(controller,task)
        except RuntimeError as exc:
            if 'No fresh frame from' not in str(exc) or attempt==3:
                raise
            ctx['trace'].log('image_retry',reason='missing_frame',attempt=attempt+1)
            controller.gate.check()
            time.sleep(.035)


def first_images(read, controller, name, ctx):
    """Read through the course API, keeping its age checks and the latest whole sample."""
    if ctx.get('initial_read'):
        return read(controller,name)
    ctx['initial_read'] = True
    for attempt in range(4):
        try:
            images = read(controller,name)
        except RuntimeError as exc:
            if 'No fresh frame from' not in str(exc) or attempt==3:
                raise
            issue = 'missing_frame'
        else:
            if attempt==3:
                return images
            front = images['front']
            if front.shape!=(480,640,3) or front.dtype!=np.uint8:
                return images
            r,g,b = front[::3,::3].astype(np.int16).transpose(2,0,1)
            if np.count_nonzero(r-np.maximum(g,b)>10)<12:
                issue = 'red_unclear'
            elif name=='stack' and np.count_nonzero(g-b>10)<12:
                issue = 'green_unclear'
            elif any(np.ptp(im[::8,::8],axis=(0,1)).max()<12 for im in images.values()):
                issue = 'flat_view'
            else:
                return images
        ctx['trace'].log('image_retry',reason=issue,attempt=attempt+1)
        controller.gate.check()
        time.sleep(.035)


class ContrastLocator(FrontCubeLocator):
    """Use relative colour and one connected silhouette when ordinary RGB detection fails."""
    @staticmethod
    def _colored_pixels(rgb, color):
        if color not in ('red','green'):
            return None
        r,g,b = np.asarray(rgb,dtype=np.int16).transpose(2,0,1)
        primary,other = (r,np.maximum(g,b)) if color=='red' else (g,np.maximum(r,b))
        diff = primary-other
        mask = (primary>=32)&(diff>=12)&(5*diff>=primary)
        mask = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
        candidates = []
        for i in range(1,n):
            x,y,w,h,area = stats[i]
            if (min(w,h)>=10 and max(w,h)<=125 and min(w,h)>=.52*max(w,h)
                    and area>=.45*w*h and x>0 and y>0 and x+w<rgb.shape[1] and y+h<rgb.shape[0]):
                candidates.append((area,i))
        candidates.sort(reverse=True)
        if not candidates or (len(candidates)>1 and candidates[1][0]>.45*candidates[0][0]):
            return None
        y,x = np.where(labels==candidates[0][1])
        return np.c_[x+.5,y+.5]


def retry_center(locator, rgb, color):
    """Refit a physical 30 mm cube. Never clip or manufacture a center."""
    pose = locator.locate_oriented(rgb,color,max_residual_px=3)
    if pose is not None:
        return pose
    retry = ContrastLocator(locator.intrinsics,locator.world_to_camera)
    result = retry.locate_oriented(rgb,color,max_residual_px=3)
    if result is not None:
        return result
    from track1.stack_field import exposure_mask
    mask = exposure_mask(rgb, color)
    if mask is None:
        return None
    adjusted = np.zeros_like(rgb)
    adjusted[mask] = np.minimum(rgb[mask].astype(float)*2, 255).astype(np.uint8)
    return locator.locate_oriented(adjusted, color, max_residual_px=3)
