import cv2

def click_pt2d(img):
    pt1 = None
    pt2 = None
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal pt1, pt2
        if event == cv2.EVENT_LBUTTONDOWN:
            pt1 = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            pt2 = (x, y)
            
        # Create a copy of original image to draw points on
        img_show = img.copy()
        if pt1 is not None:
            cv2.circle(img_show, pt1, 3, (0,255,0), -1)
        if pt2 is not None:
            cv2.circle(img_show, pt2, 3, (0,0,255), -1)
        cv2.imshow('image', img_show)

    cv2.namedWindow('image')
    cv2.setMouseCallback('image', mouse_callback)
    
    # Show initial image
    cv2.imshow('image', img)
    
    # Wait for enter key
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == 13:  # Enter key
            break
            
    cv2.destroyAllWindows()
    return pt1, pt2


if __name__ == "__main__":
    img = cv2.imread("./data/color/000000.png")
    pt1, pt2 = click_pt2d(img)
    print(pt1, pt2)

