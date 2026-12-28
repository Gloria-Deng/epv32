"""Reproduce day-4 YOLOX label clipping and object ordering from day-1 annotations."""


def coco_class(source, source_class):
    if source == "mio":
        return {"car": 0, "bus": 5, "articulated_truck": 7, "single_unit_truck": 7,
                "pickup_truck": 7, "work_van": 7, "motorized_vehicle": 7}.get(source_class)
    return {"Car": 0, "Buses": 5, "Trucks": 7, "Tractor": 7,
            "Semi-Trailers": 7, "Empty Semi-Trailers": 7}.get(source_class)


def training_objects(annotations, size, source):
    width, height = size
    objects = []
    for annotation in annotations:
        class_id = coco_class(source, annotation["source_class"])
        if class_id is None:
            continue
        left = max(0., float(annotation["left"]))
        top = max(0., float(annotation["top"]))
        right = min(float(width), float(annotation["left"]) + float(annotation["width"]))
        bottom = min(float(height), float(annotation["top"]) + float(annotation["height"]))
        box_width, box_height = right-left, bottom-top
        if box_width < 2 or box_height < 2:
            continue
        objects.append((class_id, (left, top, box_width, box_height)))
    return objects
