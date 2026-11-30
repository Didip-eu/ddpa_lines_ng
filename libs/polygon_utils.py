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


def dilate_line_strips( centerlines_n2xy: list[np.ndarray], 
                        line_heights: list[int], 
                        line_attribute:str='baseline', 
                        step=1, 
                        window=4, 
                        patience=100, 
                        centerline_offset_ratio=0.0 ) -> list[np.ndarray]:
    """Dilate the line strips from their baseline skeleton, while checking for overlaps.
    By default, the dilation constructs strips of ever increasing thickness, while 
    keeping the baseline (or centerline) fixed.
    
    Args:
        centerline_n2xy (np.ndarray): a (N,2) sequence of (x,y) points.
        line_attribute (str): reference line axis ('baseline' or 'centerline').
        step (int): height increment step for dilation.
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
        tuple(list[np.ndarray], list[int]]): a pairs of lists, with the contours, 
            as arrays of (x,y) points, and the final height values for the corresponding lines.
    """
    def offset( cl: np.ndarray, height, ratio ):
        out_cl = np.copy( cl )
        out_cl[:,1] -= int( height * ratio)
        return out_cl

    strip_func = line_from_centerline if line_attribute=='centerline' else strip_from_baseline
    original_heights = line_heights[:]
    last_change_heights = line_heights[:]
    line_status = [ False ] * len(line_heights)
    current_line_status = line_status[:]
    no_change_count = 0

    # check intersection of every polygon with its <window> nearest neighbors
    comparison_matrix = []
    sz = len(centerlines_n2xy)
    for i in range(sz):
        for j in range(0,sz-i):
            if i!=j and abs(i-j)<window:
                comparison_matrix.append( (i,j) )

    while True:
        # construct a polygon for each centerline and check for intersections 
        polygons = [ shapely.polygons(shapely.linearrings( strip_func( cl, line_heights[l] ))) 
                    for l, cl 
                    in enumerate( centerlines_n2xy) ]
        for i,j in comparison_matrix:
                if shapely.intersects(polygons[i], polygons[j]):
                    line_status[i]=True
                    line_status[j]=True
        
        if line_status != current_line_status:
            current_line_status = line_status
            last_change_heights = line_heights[:]
        else:
            no_change_count += 1
            if no_change_count > patience:
                break
        for h in range(len(line_heights)): 
            if not line_status[h]:
                line_heights[h] += step

    # building final polygons
    final_heights = list([ last_change_heights[h]-step for h in range(len(line_heights )) ]) if last_change_heights != original_heights else original_heights 
    final_strips = list([ strip_func( centerlines_n2xy[h], final_heights[h]) for h in range(len(line_heights))] )

    return final_strips, final_heights



# TESTS ##################

def test_polygon_dilation_one_line():
    line_array = [ 
            np.array([[201,436],[369,436],[425,436],[555,434],[661,436],
                      [809,431],[1110,436],[1298,437],[1362,442],[1427,442],
                      [1500,442],[1616,442],[1798,444],[2006,450],[2088,450],
                      [2186,455],[2291,461]]) 
    ]

    contours, heights =dilate_line_strips( line_array, [13], patience=50 )

    assert len(contours) == 1
    assert heights[0]==13

def test_polygon_dilation_two_lines():
    line_array = [
            np.array([[201,436],[369,436],[425,436],[555,434],[661,436],
                      [809,431],[1110,436],[1298,437],[1362,442],[1427,442],
                      [1500,442],[1616,442],[1798,444],[2006,450],[2088,450],
                      [2186,455],[2291,461]]),
            np.array([[191,808],[317,809],[400,807],[482,803],[536,804]])
    ]

    contours, heights=dilate_line_strips( line_array, [13,13], patience=50 )

    assert len(contours) == 2
    assert heights[0]==13
    assert heights[1]==13
