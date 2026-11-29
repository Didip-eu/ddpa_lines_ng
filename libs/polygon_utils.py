import numpy as np
import copy
import shapely


def polygon_from_baseline(baseline_n2xy: list[tuple[int,int]], x_height: int, factor: float, ltrb: tuple[int,int,int,int]=tuple()) -> list[tuple[int,int]]:
    """
    Given a baseline, construct the strip-shaped polygon with given height.

    Args:
        baseline_n2xy (list[tuple[int,int]]): a sequence of (x,y) points.
        x_height (float): the line x_height.
        factor (float): scaling factor
        ltrb (tuple[int,int,int,int]): LTRB constraint of containing region: if not empty (default),
            shift coordinates that would otherwise exceed the region's boundaries.
    Returns:
        list[tuple[int,int]]: a (N,2) clockwise sequence of (x,y) points.
    """
    raw_polygon = strip_from_centerline( np.array( baseline_n2xy )-[0,x_height/2], int(x_height*factor) )
    if ltrb:
        return np.clip( raw_polygon, ltrb[:2], ltrb[2:] ).tolist()
    return raw_polygon.tolist()


def strip_from_centerline(centerline_n2xy: np.ndarray, height: float) -> np.ndarray:
    """
    Given a centerline, construct the strip-shaped polygon with given height.

    Args:
        centerline_n2xy (np.ndarray): a (N,2) sequence of (x,y) points.
        height (float): the strip height.
    Returns:
        np.ndarray: a (N,2) clockwise sequence of (x,y) points.
    """
        # degenerate case: centerline is an actual flat line
    if centerline_n2xy.shape==(2,2) and centerline_n2xy[0,1]==centerline_n2xy[1,1]:
        baseline = np.array( centerline_n2xy - int(height/2))
        topline = (baseline+height)[::-1]
        return np.concatenate( (topline, baseline) ).astype('int32')

    left_dummy_pt = np.array( [ 2*centerline_n2xy[0][0]-centerline_n2xy[1][0], 2*centerline_n2xy[0][1]-centerline_n2xy[1][1] ])
    right_dummy_pt = np.array( [ 2*centerline_n2xy[-1][0]-centerline_n2xy[-2][0], 2*centerline_n2xy[-1][1]-centerline_n2xy[-2][1] ])
    centerline_n2xy = np.concatenate( [ [left_dummy_pt], centerline_n2xy, [right_dummy_pt] ], dtype='float')

    vertebras_n2xy = []
    vertebra_north_south_2xy = np.array([[0,-height/2], [0,height/2]])
    for ctr_idx in range(1,len(centerline_n2xy)-1):
        left, mid, right = centerline_n2xy[ctr_idx-1:ctr_idx+2]
        try:
            rotation_matrix = bisection_rotation_matrix( left-mid, right-mid )
            rotated_vertebra_north_south_2xy=np.matmul( rotation_matrix, vertebra_north_south_2xy.T).T
            vertebras_n2xy.append( rotated_vertebra_north_south_2xy + mid ) # shift to actual pos.
        except Exception as e:
            #print(f"Warning: Could not build vertebra from this point: {e}")
            continue
    vertebras_n2xy = np.stack(vertebras_n2xy)
    contour_pts_n2xy = np.concatenate( [vertebras_n2xy[:,0], vertebras_n2xy[::-1,1], vertebras_n2xy[0:1,0]])
    return contour_pts_n2xy.astype('int32')

def strip_from_baseline(baseline_n2xy: np.ndarray, height: float) -> np.ndarray:
    """
    Convenience function that constructs the strip-shaped polygon out of the baseline.

    Args:
        baseline_n2xy (np.ndarray): a (N,2) sequence of (x,y) points.
        height (float): the strip height.
    Returns:
        np.ndarray: a (N,2) clockwise sequence of (x,y) points.

    """
    centerline = np.copy( baseline_n2xy )
    centerline[:,1] -= int(height/2)
    return strip_from_centerline( centerline, height )

def bisection_rotation_matrix(left, right):
    """ Given 2 vectors <left> and <right>, return the matrix that rotates a vertical vector 
    such that it bisects the angle formed by <left> and <right>.

    left (float): a 2D vector/pt.
    right (float): a 2D vector/pt.
    """
    # special case (1): vertical segment
    if np.isclose(left[0], right[0]):
        raise ValueError("Vertical segment: abort.")
    # special case (2): colinear, horizontal vectors
    if np.isclose(left[1], right[1]): 
        return np.identity(2)
    alpha, beta, gamma = 0, 0, 0
    if left[0] == 0 and right[0] != 0: # L vector is horizontal
        beta = np.arctan(right[1]/right[0])
        gamma = beta/2
    elif right[0] == 0 and left[0] != 0: # R vector is horizontal
        alpha = np.arctan(left[1]/left[0]) 
        gamma = -alpha/2
    else:
        alpha = np.arctan(left[1]/left[0]) 
        beta = np.arctan(right[1]/right[0]) 
        gamma = ( alpha + beta ) / 2
    cosg, sing = np.cos( gamma ), np.sin( gamma )
    rotation_matrix = np.array([[cosg, -sing],[sing, cosg]])
    return rotation_matrix


def dilate_line_strips( segmentation_dict: dict, step=1, window=4, patience=100, centerline_offset_ratio=0.0, check=False ) -> dict:
    """Dilate the line strips from their baseline skeleton, while checking for overlaps.
    By default, the dilation constructs strips of ever
    increasing thickness, while keeping the baseline fixed; if the input dictionary does
    not contain a 'baseline' attribute or the centerline_offset_ratio parameter is set, the
    'centerline' is used instead.
    
    Args:
        segmentation_dict (dict): segmentation dictionary, where each line stores the
            the centerline and/or the baseline and, for better outcomes, the x-height.
        step (int): increment step for dilation.
        window (int): window size to be used for checking intersecting lines.
        patience (int): the dilation loops stops after <patience> iterations produced
            no change to the line intersections; this parameter also works as a safeguard 
            for aberrant cases (just a couple of lines in the file, far apart from each other):
            since the dilation does not result in any topological change, the lines are returned
            in their original shape.
        offset_ratio (float): offset of the polygon axes with respect to their centerlines,
            as a ratio of the line's x-height (not used if baselines are the reference).
        check (bool): last check for intersecting lines before returning.

    Returns:
        dict: segmentation label with original x-heights and updated polygons.
    """
    # get line references
    if 'regions' not in segmentation_dict or len(segmentation_dict['regions']) == 0:
        return segmentation_dict
    segmentation_dict = copy.deepcopy( segmentation_dict )

    lines = list([ l for r in segmentation_dict['regions'] if 'lines' in r for l in r['lines'] ])
    if not lines:
        return segmentation_dict

    # dummy 
    def offset( cl: np.ndarray, height, ratio ):
        out_cl = np.copy( cl )
        out_cl[:,1] -= int( height * ratio)
        return out_cl

    strip_func, line_attribute = strip_from_baseline, 'baseline'
    if False in [ 'baseline' in l for l in lines ] or centerline_offset_ratio > 0:
        if False in [ 'centerline' in l for l in lines ]:
            print("Every line dictionary must contain either a 'baseline' or 'centerline' attribute!. Abort.")
            return {}
        strip_func, line_attribute = strip_from_centerline, 'centerline'

    sorted_lines = sorted(lines, key=lambda l: np.array(l[line_attribute])[:,1].mean() )
    line_to_height = { l:[ld['x-height'], False] for l,ld in enumerate(sorted_lines)}
    current_line_status, last_change_heights = zip( *line_to_height.values())
    no_change_count = 0

    comparison_matrix = []
    sz = len(sorted_lines)
    for i in range(sz):
        for j in range(0,sz-i):
            if i!=j and abs(i-j)<window:
                comparison_matrix.append( (i,j) )

    while True:
        # construct a polygon for each centerline and check for intersections 
        polygons = [ shapely.polygons(shapely.linearrings( strip_func( np.array( ld[line_attribute] ), line_to_height[l][0] ))) 
                    for l, ld 
                    in enumerate( sorted_lines) ]
        for i,j in comparison_matrix:
                if shapely.intersects(polygons[i], polygons[j]):
                    # freeze the lines
                    line_to_height[i][1]=True
                    line_to_height[j][1]=True
        
        line_heights, line_status = zip(*line_to_height.values())
        if line_status != current_line_status:
            current_line_status = line_status
            last_change_heights = line_heights
        else:
            no_change_count += 1
            if no_change_count > patience:
                break
        for k,v in line_to_height.items(): 
            if not v[1]:
                line_to_height[k][0] += step

    # building final polygons
    for k,_ in line_to_height.items():
        line_to_height[k][0] = last_change_heights[k]-step
        sorted_lines[k]['coords'] = offset( strip_func( np.array( sorted_lines[k][line_attribute]), line_to_height[k][0]), line_to_height[k][0], centerline_offset_ratio).tolist()

    # check-only
    if not check:
        return segmentation_dict

    polygons = shapely.polygons( [ shapely.linearrings( np.array(sl['coords'])) for sl in sorted_lines ] )
    for i,j in comparison_matrix:
        if shapely.intersects(polygons[i], polygons[j]):
            return {}

    return segmentation_dict


# TESTS ##################

def test_polygon_dilation_one_line():
    segdict_orig = { "metadata": { "created": "2026-11-27T19:09:48", "creator": "ch-lat:fsdb.py", "comments": "" }, "image_filename": "6f3b58e3ef082777e98581384fd1be28.img.jpg", "image_width": 2500, "image_height": 1437, "regions": [ { "id": "r0", "coords": [ [ 159, 190 ], [ 2334, 190 ], [ 2334, 826 ], [ 159, 826 ] ], "lines" : [ { "id": "r0l9", "centerline": [ [ 201, 430 ], [ 369, 430 ], [ 425, 430 ], [ 555, 428 ], [ 661, 430 ], [ 809, 425 ], [ 1110, 430 ], [ 1298, 431 ], [ 1362, 436 ], [ 1427, 436 ], [ 1500, 436 ], [ 1616, 436 ], [ 1798, 438 ], [ 2006, 444 ], [ 2088, 444 ], [ 2186, 448 ], [ 2291, 455 ] ], "baseline": [ [ 201, 436 ], [ 369, 436 ], [ 425, 436 ], [ 555, 434 ], [ 661, 436 ], [ 809, 431 ], [ 1110, 436 ], [ 1298, 437 ], [ 1362, 442 ], [ 1427, 442 ], [ 1500, 442 ], [ 1616, 442 ], [ 1798, 444 ], [ 2006, 450 ], [ 2088, 450 ], [ 2186, 455 ], [ 2291, 461 ] ], "coords": [ [ 2291, 461 ], [ 2185, 455 ], [ 2088, 450 ], [ 2006, 450 ], [ 1798, 444 ], [ 1616, 442 ], [ 1500, 442 ], [ 1427, 442 ], [ 1362, 442 ], [ 1298, 437 ], [ 1110, 436 ], [ 809, 431 ], [ 661, 436 ], [ 555, 434 ], [ 426, 436 ], [ 425, 436 ], [ 369, 436 ], [ 201, 436 ], [ 201, 430 ], [ 201, 424 ], [ 369, 424 ], [ 425, 423 ], [ 555, 422 ], [ 661, 424 ], [ 809, 419 ], [ 1110, 424 ], [ 1298, 425 ], [ 1362, 430 ], [ 1427, 430 ], [ 1500, 430 ], [ 1616, 430 ], [ 1798, 432 ], [ 2006, 438 ], [ 2007, 438 ], [ 2088, 438 ], [ 2186, 442 ], [ 2291, 449 ], [ 2291, 455 ] ], "x-height": 13 } ] } ], "type": "centerlines", "text_direction": "horizontal-lr" }

    segdict=dilate_line_strips( segdict_orig, patience=50 )

    assert len(segdict) > 0
    lines = [ l for r in segdict['regions'] if 'lines' in r  for l in r['lines']] 
    assert len(lines) == 1
    assert lines[0]['x-height']==13

def test_polygon_dilation_two_lines():
    segdict_orig = { "metadata": { "created": "2026-11-27T19:09:48", "creator": "ch-lat:fsdb.py", "comments": "" }, "image_filename": "6f3b58e3ef082777e98581384fd1be28.img.jpg", "image_width": 2500, "image_height": 1437, "regions": [ { "id": "r0", "coords": [ [ 159, 190 ], [ 2334, 190 ], [ 2334, 826 ], [ 159, 826 ] ], "lines" : [ { "id": "r0l9", "centerline": [ [ 201, 430 ], [ 369, 430 ], [ 425, 430 ], [ 555, 428 ], [ 661, 430 ], [ 809, 425 ], [ 1110, 430 ], [ 1298, 431 ], [ 1362, 436 ], [ 1427, 436 ], [ 1500, 436 ], [ 1616, 436 ], [ 1798, 438 ], [ 2006, 444 ], [ 2088, 444 ], [ 2186, 448 ], [ 2291, 455 ] ], "baseline": [ [ 201, 436 ], [ 369, 436 ], [ 425, 436 ], [ 555, 434 ], [ 661, 436 ], [ 809, 431 ], [ 1110, 436 ], [ 1298, 437 ], [ 1362, 442 ], [ 1427, 442 ], [ 1500, 442 ], [ 1616, 442 ], [ 1798, 444 ], [ 2006, 450 ], [ 2088, 450 ], [ 2186, 455 ], [ 2291, 461 ] ], "coords": [ [ 2291, 461 ], [ 2185, 455 ], [ 2088, 450 ], [ 2006, 450 ], [ 1798, 444 ], [ 1616, 442 ], [ 1500, 442 ], [ 1427, 442 ], [ 1362, 442 ], [ 1298, 437 ], [ 1110, 436 ], [ 809, 431 ], [ 661, 436 ], [ 555, 434 ], [ 426, 436 ], [ 425, 436 ], [ 369, 436 ], [ 201, 436 ], [ 201, 430 ], [ 201, 424 ], [ 369, 424 ], [ 425, 423 ], [ 555, 422 ], [ 661, 424 ], [ 809, 419 ], [ 1110, 424 ], [ 1298, 425 ], [ 1362, 430 ], [ 1427, 430 ], [ 1500, 430 ], [ 1616, 430 ], [ 1798, 432 ], [ 2006, 438 ], [ 2007, 438 ], [ 2088, 438 ], [ 2186, 442 ], [ 2291, 449 ], [ 2291, 455 ] ], "x-height": 13 }, { "id": "r0l24", "centerline": [ [ 191, 802 ], [ 317, 803 ], [ 400, 801 ], [ 482, 797 ], [ 536, 798 ] ], "baseline": [ [ 191, 808 ], [ 317, 809 ], [ 400, 807 ], [ 482, 803 ], [ 536, 804 ] ], "coords": [ [ 536, 804 ], [ 482, 803 ], [ 400, 807 ], [ 317, 809 ], [ 191, 808 ], [ 191, 802 ], [ 191, 796 ], [ 317, 797 ], [ 400, 795 ], [ 482, 791 ], [ 536, 792 ], [ 536, 798 ] ], "x-height": 13 } ] } ], "type": "centerlines", "text_direction": "horizontal-lr" }

    segdict=dilate_line_strips( segdict_orig, patience=50 )

    assert len(segdict) > 0
    lines = [ l for r in segdict['regions'] if 'lines' in r  for l in r['lines']]
    assert len(lines) == 2
    assert lines[0]['x-height']==13
    assert lines[1]['x-height']==13

