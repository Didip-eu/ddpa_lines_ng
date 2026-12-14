#!/usr/bin/env python3

# nprenet@gmail.com
# 11.2025

"""
Line detection app, i.e. the specialized, fsdb-specific version:
+ inference is run on the regions detected by the layout app, provided a class name (ex. `Wr:Oldtext`) 
+ each region is processed in patches (default: 1024x1024), assuming that the model used has been trained accordingly

For more options (page-wide inference, flexible row/col processing, NN prediction cache), see its fully-featured companion `ddp_line_detect_full.py`.
In both apps, the heavy lifting is done by the Mask-RCNN model defined in module `ddp_lineseg_train`.

Output formats: 
+ PageXML: core polygon and baseline only.
+ JSON: custom format, including features that are not in the PageXML spec: centerline, line height.

Example calls::
    
    export FSDB_ROOT=~/tmp/data/1000CV
    PYTHONPATH=. python3 ./bin/ddp_line_detect --img_paths "${FSDB_ROOT}"/*/*/d9ae9ea49832ed79a2238c2d87cd0765/*layout.crops/*OldText*.jpg --model_path best.mlmodel --region_classes Wr:OldText

    # patch-trained model, exporting raw polygons (instead of abstract reconstructions)
    PYTHONPATH=. python3 ./bin/ddp_line_detect --img_paths "${FSDB_ROOT}"/*/*/d9ae9ea49832ed79a2238c2d87cd0765/*layout.crops/*OldText*.jpg --model_path best.mlmodel --region_classes Wr:OldText --raw_polygons

Notes:

+ GPU can be an issue on very large images---use PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
"""
# stdlib
import sys
from pathlib import Path
import json
import re
import sys
from datetime import datetime
import logging
from time import time
import traceback

# 3rd party
from PIL import Image, UnidentifiedImageError
import numpy as np

# Didip
import fargv
fargv.util.verbosity=1 # for --help to display option descriptions
from fargv import FargvChoice, FargvInt, FargvFloat, FargvPositional, FargvTuple
from segtformats import segtformats as sgf

# local

src_root = Path(__file__).parents[1]
sys.path.append( str( src_root ))
from libs import seglib, line_geometry as lgm
from libs.train_utils import duration_estimate
from libs import segmodel as sgm
from libs import polygon_utils as pu

logging_format="%(asctime)s - %(levelname)s: %(funcName)s - %(message)s"
logging_levels = {0: logging.ERROR, 1: logging.WARNING, 2: logging.INFO, 3: logging.DEBUG }
logging.basicConfig( level=logging.INFO, format=logging_format, force=True )
logger = logging.getLogger(__name__)

logging.getLogger('PIL').setLevel(logging.INFO)


p = {
        "appname": "lines",
        "model_path": str(src_root.joinpath("best.mlmodel")),
        "img_paths": FargvPositional(default=[]),
        "charter_dirs": [],
        "region_classes": (["Wr:OldText"], "Names of the layout-app regions on which lines are to be detected. Eg. '[Wr:OldText']. If empty (default), detection is run on the entire page."),
        "img_suffix": (r".img.*p*g", "Image file suffix."),
        "layout_suffix": (".layout.pred.json", "Regions are given by segmentation file that is <img name stem><suffix>."),
        "line_attributes": (["centerline", "x-height"], "Non-standard line properties to be included in the dictionary."),
        "output_format": FargvChoice(["json", "xml", "none"], description="Segmentation output: json=<JSON file>, xml=<PageXML file>, none=nothing (for testing and timing)"),
        'out_file': ('auto', "If empty, output to standard output; otherwise, output to file <out_file>; set to 'auto' (default) for output to file <output_dir>/<input stem>.<appname>.pred.<output format>."),
        "output_dir": ('', "Output directory; if not provided, defaults to the image path's parent."),
        'mask_threshold': (.6, "In the post-processing phase, threshold to use for line soft masks."),
        'box_threshold': (0.75, "Threshold used for line bounding boxes."),
        'apply_model_thresholds': (True, "If true, any threshold passed as parameter overrides model's built-in thresholds."),
        'patch_size': (1024, "Process the image by <patch_size>*<patch_size> patches"),
        'raw_polygons': (False, "Serialize polygons as resulting from the NN (default); otherwise, construct the abstract polygons from centerlines."),
        'device': FargvChoice(['cpu','gpu','cuda', 'cuda:0', 'cuda:1', 'cuda:2', 'cuda:3'], description="Computing device -- 'cuda' or 'gpu' defaults to 'cuda:0'."),
        'line_height_factor': (1.0, "Factor (within (0,1]) to be applied to the polygon height: allows for extracting polygons that extend above and below the core line-unused if 'raw_polygons' set"),
        'dilate_polygons': (False, "If True, increase line polygons thickness to the maximum value that does not cause overlaps."),
        'overwrite_existing': (True, "Write over existing output file (default)."),
        'timer': (0, "Aggregate performance metrics. A strictly positive integer <n> computes the mean time for every batch of <n> images."),
        'timer_logs': ('stdout', "Filename for timer logs."),
        'verbosity': (2,"Verbosity levels: 0 (quiet), 1 (WARNING), 2 (INFO-default), 3 (DEBUG)"),
}


def check_patch_size_against_model( live_model: dict, patch_size ):
    if 'train_style' in live_model.hyper_parameters:
        if live_model.hyper_parameters['train_style'] != 'patch':
           logger.warning('The model being loaded was _not_ trained on fixed-size patches: expect suboptimal results.')
        elif live_model.hyper_parameters['img_size'][0] != args.patch_size:
           logger.warning('The model being loaded is trained on {}x{} patches, but the script uses a {} patch size argument: overriding patch_size value with model-stored size.'.format( *live_model.hyper_parameters['img_size'], args.patch_size))
           return live_model.hyper_parameters['img_size'][0]
    return patch_size

def build_segdict_composite( img_metadata, boxes, segmentation_records, line_attributes, contour_tolerance=4.0, line_height_factor=1.0):
    """
    Construct the region + line segmentation dictionary.

    Args:
        img_metadata (dict): original image's metadata.
        boxes (list[tuple]): list of LTRB coordinate vectors, one for each region.
        segmentation_records (list[tuple[np.ndarray, list[tuple]]]): a list of N tuples (one per region) with
            - label map (np.ndarray)
            - a list of line attribute dicts (label, centroid pt, ..., area, polygon_coords)
        contour_tolerance (float): value for contour approximation (default: 4)

    Return:
        dict: a segmentation dictionary
    """
    segdict = { 'metadata': {'created': str(datetime.now().isoformat('T','seconds')), 'creator': __file__, }}
    segdict.update( img_metadata )
    segdict['line_height_factor']=line_height_factor
    logger.debug(segdict)
    segdict['regions']=[]

    region_id = 0
    for box, record in zip(boxes, segmentation_records):
        this_region_lines = []
        line_id = 0
        _, atts = record
        offset = np.array([box[1],box[0]])
        centroid_ys = [] 
        for att_dict in atts:
            label, polygon_coords, centroid, line_height, centerline, baseline = [ att_dict[k] for k in ('label','polygon_coords','centroid','line_height', 'centerline', 'baseline')]
            # adding box offsets
            polygon_coords += offset.astype(polygon_coords.dtype)
            centroid_ys.append( centroid[0].item() )
            baseline += offset.astype(baseline.dtype)
            centerline += offset.astype(centerline.dtype)
            dict_line_entry = {'id': f'r{region_id}l{line_id}', 'coords': polygon_coords[:,::-1].astype('int').tolist(), 'baseline': baseline[:,::-1].astype('int').tolist() }
            if 'x-height' in line_attributes:
                dict_line_entry['x-height']=int(line_height)
            if 'centerline' in line_attributes:
                dict_line_entry['centerline']=centerline[:,::-1].tolist() # yx to xy
            this_region_lines.append( dict_line_entry )
            line_id += 1
        line_spacings = np.array(centroid_ys[1:]) - np.array(centroid_ys[:-1])
        line_spacing_avg, line_spacing_min, line_spacing_max, line_spacing_std = [ int(v.item()) for v in (np.mean(line_spacings), np.min(line_spacings), np.max(line_spacings), np.std(line_spacings)) ] if len(centroid_ys)>1 else (-1,-1,-1,-1)
        segdict['regions'].append( { 
            'id': f'r{region_id}', 'type': 'text_region', 
            'coords': [[int(pt[0]),int(pt[1])] for pt in ([box[0],box[1]],[box[2],box[1]],[box[2],box[3]],[box[0],box[3]])], 
            'line_spacing': {'avg': line_spacing_avg, 'min': line_spacing_min, 'max': line_spacing_max, 'std': line_spacing_std }, 
            'lines': this_region_lines } )
        region_id += 1

    return segdict


def pack_fsdb_inputs_outputs( args:dict, layout_suffix:str ) -> list[tuple]:
    """
    Compile image files and/or charter paths in the CLI arguments.
    No existence check on the dependency (layout segmentation path).

    Args:
        dict: the parsed arguments.
        layout_suffix (str): suffix of the expected layout segmentation file.
    Returns:
        list[tuple]: a list of triplets (<img file path>, <layout file path>, <output file path>)
    """
    all_img_paths = set([ Path(p) for p in args.img_paths ])

    for charter_dir in args.charter_dirs:
        charter_dir_path = Path( charter_dir )
        if charter_dir_path.is_dir() and charter_dir_path.joinpath("CH.cei.xml").exists():
            new_imgs = charter_dir_path.glob("*{}".format(args.img_suffix))
            all_img_paths = all_img_paths.union( charter_dir_path.glob("*{}".format(args.img_suffix)))
    path_triplets = []
    for img_path in all_img_paths:
        img_stem = re.sub(r'{}$'.format( args.img_suffix), '', img_path.name )
        layout_path = Path( re.sub(r'{}$'.format( args.img_suffix), layout_suffix, str(img_path) ))
        if layout_path == img_path:
            raise FileNotFoundError( "Layout segmentation file {} cannot be identical to image path: check that the -img_suffix has been set correctly (suggestion: -img_suffix '{}')".format(layout_path, re.sub(r'^[^.]+(\..+)$', r'\1', img_path.name)))
        if args.out_file == 'auto':
            output_dir = img_path.parent if not args.output_dir else Path(args.output_dir)
            path_triplets.append( ( img_path, layout_path, output_dir.joinpath( f'{img_stem}.{args.appname}.pred.{args.output_format}')))
        elif args.out_file:
            path_triplets.append( ( img_path, layout_path, Path(out_file)))
        else:
            path_triplets.append( ( img_path, layout_path, None ))
    #return path_triplets
    return sorted( path_triplets, key=lambda x: str(x))


if __name__ == "__main__":

    args, _ = fargv.parse( p )

    if args.verbosity != 2:
        logging.basicConfig( level=logging_levels[args.verbosity], format=logging_format, force=True )

    if not args.region_classes:
        logger.info("The 'region_classes' parameter must contain at least one valid region name (from the layout app).a)")
        sys.exit()

    if not Path( args.model_path ).exists():
        raise FileNotFoundError(args.model_path)

    thresholds = {'mask_threshold': args.mask_threshold, 'box_threshold': args.box_threshold }
    if args.apply_model_thresholds:
        thresholds = lgm.thresholds_from_model( args.model_path, thresholds )
    logger.debug(f"Thresholds = {thresholds}")

    live_model = sgm.SegModel.load( args.model_path ) 

    if args.line_height_factor != 1.0:
        if args.raw_polygons:
            logger.warning("'--raw_polygons' option set: ignoring the line height factor ({}).".format( args.line_height_factor))
        if args.dilate_polygons:
            logger.warning("'--dilate_polygons' option set: ignoring the line height factor ({}).".format( args.line_height_factor))
            

    # Store aggregate computation time for every batch of <args.timer> images 
    timer_means = []
    start_time = time()
    timer_logs = sys.stdout
    if args.timer > 0 and args.timer_logs != 'stdout':
        try:
            timer_logs = open( args.timer_logs, 'w') 
            timer_logs.write("ImageIndex\tAvg/{}\tRunningAvg\n".format(args.timer))
            timer_logs.close()
        except IOError as e:
            logger.warning("Failed to open timer logs '{}'".format( timer_logs ))

    computing_device='cpu'
    if args.device == 'cuda' or args.device == 'gpu':
        computing_device='cuda:0'
    else:
        computing_device = args.device

    charter_iterator = pack_fsdb_inputs_outputs( args, args.layout_suffix )
    for img_idx, img_triplet in enumerate( charter_iterator ):
        img_path, layout_file_path, output_file_path = img_triplet
        logger.info(f"image_path={img_path}")
        logger.debug( "layout_path={}, output path={}".format(layout_file_path, output_file_path))
        if not args.overwrite_existing and output_file_path.exists():
            logger.debug("File {} exists: skipped.".format( output_file_path ))
            continue
        try:
            with Image.open( img_path, 'r' ) as img:

                img_metadata = { 'image_filename': str(img_path.name), 'image_width': img.size[0], 'image_height': img.size[1] }
                binary_mask, segdict = None, {}

                # Find layout data (=text regions)
                if not layout_file_path.exists():
                    logger.warning("{}\tCould not find layout segmentation file {}. Skipping item.".format( img_path, layout_file_path.name ))
                    continue
                
                with open(layout_file_path, 'r') as regseg_if:
                    layout_data = tuple()

                    segformat = sgf.get_format( layout_file_path )

                    # Case 1: DiDip-style segmentation dictionary, from Page or JSON
                    segdict = sgf.segmentation_dict_from_page_xml( layout_file_path ) if segformat == sgf.SegFormat.PAGE else json.load( regseg_if )
                    if segformat in [ sgf.SegFormat.PAGE, sgf.SegFormat.JSON ]:
                        logger.debug("Extracting text regions from file {}".format( layout_file_path ))
                        layout_data = seglib.crops_from_segdict( img, segdict, force_rgb=True, ignore_empty_regions=True)
                    # Case 2: extract crops from YOLO layout analysis file
                    else:
                        layout_data = seglib.layout_regseg_to_crops( img, segdict, args.region_classes, force_rgb=True )
                    if not layout_data:
                        logger.warning("Could not find relevant region in the layout segmentation file {}. Skipping item.".format( layout_file_path ))
                        continue
                    crops_pil, boxes, _ = layout_data 
                    logger.debug(f"{crops_pil}, {boxes}")

                    binary_masks = []
                    for crop_idx, crop_whc in enumerate(crops_pil):
                        logger.debug(f"Processing crop #{crop_idx}")
                        binary_mask = None
                        # Inference from fixed-size patches
                        patch_size = check_patch_size_against_model( live_model, args.patch_size )
                        try:
                            binary_mask = lgm.binary_mask_from_fixed_patches( crop_whc, patch_size=patch_size, model=live_model, mask_threshold=thresholds['mask_threshold'], box_threshold=thresholds['box_threshold'], device=computing_device)
                            if binary_mask is None:
                                logger.warning("{}\tNo line mask found in crop {}: skipping item.".format( img_path, crop_idx ))
                                continue
                        except RuntimeError as e:
                            logger.warning(e)
                            logger.warning("→ falling back to CPU")
                            binary_mask = lgm.binary_mask_from_fixed_patches( crop_whc, patch_size=patch_size, model=live_model, mask_threshold=thresholds['mask_threshold'], box_threshold=thresholds['box_threshold'], device='cpu')
                        binary_masks.append( binary_mask )
                    try:
                        line_height_factor = args.line_height_factor
                        if args.dilate_polygons:
                            logger.debug("'--dilate_polygons' option: scaling factor for line reset to 1.0.")
                            line_height_factor = 1.0
                        # Post-processing: pixel maps → lines & polygons
                        segmentation_records = [ lgm.get_morphology( msk, raw_polygons=args.raw_polygons, height_factor=line_height_factor ) for msk in binary_masks ]
                        keep = [ i for i in range(len(segmentation_records)) if segmentation_records[i] is not None ]
                        if len(keep) != len(segmentation_records):
                            logger.warning("No valid segmentation record for regions {}.".format( set(range(len(segmentation_records)))-set(keep)))
                        if not keep:
                            continue
                        boxes = [ b for i,b in enumerate(boxes) if i in keep ]
                        segmentation_records = [ sr for i,sr in enumerate(segmentation_records) if i in keep ]
                        segdict = build_segdict_composite( img_metadata, boxes, segmentation_records, args.line_attributes, line_height_factor=line_height_factor ) 
                        if args.dilate_polygons:
                            segdict = seglib.dilate_polygons( segdict, patience=50)
                    except (TypeError, ValueError) as e:
                        logger.warning("{}\tFailed to polygonize line masks ({}): abort segmentation.".format( img_path, e ))
                        continue

                ############ Output #################

                sentinel_path = output_file_path.with_suffix('.stl') if output_file_path else None# protect against partial writes
                if not args.out_file: 
                    print(json.dumps(segdict))
                elif args.overwrite_existing or not output_file_path.exists() or (sentinel_path and sentinel_path.exists()):
                    open( sentinel_path, 'w' )
                    if args.output_format == 'json':
                        with open(output_file_path, 'w') as of:
                            #segdict['image_wh']=img.size
                            of.write(json.dumps( segdict, indent=4 ))
                    elif args.output_format == 'xml':
                        #segdict['image_wh']=img.size
                        sgf.page_xml_from_segmentation_dict( segdict, pagexml_filename=output_file_path )
                    sentinel_path.unlink()
                    if args.output_format != 'none':
                        logger.debug("Segmentation output saved in {}".format( output_file_path ))

                if args.timer > 0 and img_idx > 0 and img_idx % args.timer==0:
                    timer_means.append( (time()-start_time)/args.timer )
                    running_avg = np.mean(timer_means)
                    if timer_logs is sys.stdout:
                        logger.info( "Batch {}/{} (size={}): {:.4f}s/img\t Running avg: {:.4f}\tEst. time to completion: {}".format( 
                                    int(img_idx/args.timer), 
                                    int(np.ceil(len(charter_iterator)/args.timer)), 
                                    args.timer, 
                                    timer_means[-1], 
                                    running_avg, 
                                    duration_estimate(img_idx, len(charter_iterator), running_avg)))
                    else:
                        with open( timer_logs, 'a') as timer_of:
                            timer_of.write( "{}\t{:.4f}\t{:.4f}\n".format( img_idx, timer_means[-1], np.mean(timer_means)))
                    start_time = time()

        except Exception as e:
            logger.warning("{}: {}".format( img_path, e ))
            logger.warning(traceback.format_exc())
            continue
