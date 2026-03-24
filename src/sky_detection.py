# -*- coding: utf-8 -*-
"""
Created on Wed Jul  5 15:31:51 2023

@author: AusPin
"""

# Import the required libraries
import numpy as np
import cv2
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

#----------------------------Helper functions----------------------------

def get_user_choice(subdirectories):
    print("Available Subdirectories (Resources):")
    for idx, subdirectory in enumerate(subdirectories, start=1):
        print(f"{idx}. {subdirectory}")
    
    while True:
        user_choice = input("Enter the number corresponding to the subdirectory you want to process: ")
        try:
            user_choice = int(user_choice)
            if 1 <= user_choice <= len(subdirectories):
                return subdirectories[user_choice - 1]
            else:
                raise ValueError()
        except ValueError:
            print("Invalid choice. Please enter a valid number.")

def get_number_of_images(subdirectory_path):
    image_files = [file for file in os.listdir(subdirectory_path) if file.lower().endswith(('.png', '.jpg', '.jpeg'))]
    return len(image_files)

# To check if the input image has a bright or dark sky
def day_OR_night(image_path):
    inpImage = cv2.imread(image_path)

    blur = cv2.medianBlur(inpImage, 255)
    is_bright = np.mean(blur) > 90
    if (is_bright):
        return True
    else:
        return False

# Function to create an image pyramid
def create_image_pyramid(image, min_width=320, min_height=240):
    pyramid = [image]
    while True:
        height, width = image.shape[:2]
        if width <= min_width or height <= min_height:
            break
        image = cv2.resize(image, (width // 2, height // 2))
        pyramid.append(image)
    return pyramid

# Function to detect the sky region using Sobel edge detection
def gradient_image(image):
    # Convert the image to grayscale
    gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Sobel edge detection to the grayscale image
    sobel_hori = cv2.Sobel(gray_img,cv2.CV_64F,1,0)
    sobel_vert = cv2.Sobel(gray_img,cv2.CV_64F,0,1)
    
    # Combine two sobel images (horizontal and vertical) to get the gradient magnitude
    gradientImg = np.hypot(sobel_hori, sobel_vert)
    # cv2.imshow("gradient_magnitude", gradientImg.astype(np.uint8))

    return gradientImg

# To compute the optimal sky border position based on the previous computed sky border position by returnBorderPosition
def borderOptimisation(inpImage, gradientImg):
    minThresh = 5
    maxThresh = 600
    searchStep = 5
    
    samplePoints = ((maxThresh - minThresh) // searchStep) + 1  # Number of sample points in the search space
    
    # Initialise optimal border list
    borderOptimal = None
    # Initialise maximum energy function value
    energyMax = 0

    for c in range(1, samplePoints + 1):
        # Threshold used to compute optimal sky border position function based on function/equation (6)
        thresh = minThresh + ((maxThresh - minThresh) // samplePoints - 1) * (c - 1)
        
        # Obtains values signifying the sky-land border points
        bordertmp = returnBorderPosition(gradientImg, thresh)
        
        # Checking energy difference at that border point to determine if it's the optimal point in the border line
        # If it is more than the current energy maximum, the border point is recognized and assigned as the optimal border point, and the energy maximum is updated
        energyVal = energyOptimisation(bordertmp, inpImage)

        if energyVal > energyMax:
            energyMax = energyVal
            borderOptimal = bordertmp
            
    return borderOptimal

# To find or output the sky border position
def returnBorderPosition(gradientImg, thresh):
    # Creating the sky array with the size of input image's length and filling it with an intensity value of the size of the width
    skyBorder = np.full(gradientImg.shape[1], gradientImg.shape[0])

    for x in range(gradientImg.shape[1]):
        # np.argmax returns the index with the maximum intensity value on the vertical axis, highlighting the brightest point, most likely part of the boundary line
        borderPosition = np.argmax(gradientImg[:, x] > thresh)
        
        # If more than 0, it would be considered part of the sky or horizon line
        if borderPosition > 0:
            skyBorder[x] = borderPosition
            
    return skyBorder

# To find or output the energy optimization
def energyOptimisation(bordertmp, inpImage):
    # Binary mask based on estimated border values
    skyMask = create_mask(bordertmp, inpImage)
    
    # Determine ground and sky sections in the mask created, returned as a 1-D array
    groundRegion = np.ma.array(inpImage, mask=cv2.cvtColor(cv2.bitwise_not(skyMask), cv2.COLOR_GRAY2BGR)).compressed()
    groundRegion.shape = (groundRegion.size // 3, 3)
    skyRegion = np.ma.array(inpImage, mask=cv2.cvtColor(skyMask, cv2.COLOR_GRAY2BGR)).compressed()
    skyRegion.shape = (skyRegion.size // 3, 3)
    
    # Check if there are valid samples in the sky and ground regions
    if skyRegion.size == 0 or groundRegion.size == 0:
        # Handle the case where there are no valid samples
        energyVal = 0.0
        return energyVal
    
    # Calculating covariance matrix of ground and sky regions of image, returning covariance value and average RGB values of the two regions
    covarGround, averageGround = cv2.calcCovarMatrix(groundRegion, None, cv2.COVAR_NORMAL | cv2.COVAR_ROWS | cv2.COVAR_SCALE)
    covarSky, averageSky = cv2.calcCovarMatrix(skyRegion, None, cv2.COVAR_NORMAL | cv2.COVAR_ROWS | cv2.COVAR_SCALE)
    
    # Energy optimization function Jn, function/equation (1)
    gamma = 2
    energyVal = 1 / ((gamma * np.linalg.det(covarSky) + np.linalg.det(covarGround)) +
                     (gamma * np.linalg.det(np.linalg.eig(covarSky)[1]) + np.linalg.det(np.linalg.eig(covarGround)[1])))
    
    return energyVal
    
# To create a binary mask, based on the given input image and list of borderPoints
def create_mask(borderPoint, inpImage, best_daytime_mask=None):
    # Create a mask with the same dimensions as the input image
    mask = np.zeros((inpImage.shape[0], inpImage.shape[1], 1), dtype=np.uint8)

    # If the best_daytime_mask is provided, use it as the initial mask for the sky region
    if best_daytime_mask is not None:
        mask = best_daytime_mask.copy()

    # Assign intensity value 255 to pixels below the border point in the mask
    for x, y in enumerate(borderPoint):
        mask[y:, x] = 255
    
    mask = cv2.bitwise_not(mask)
    return mask

# Post-processing to improve segmentation result of masks containing gaps within non-sky region
def postprocessing(inpMask):
    kernel = np.ones((20, 20), np.uint8) * 255
    inv_inpMask = cv2.bitwise_not(inpMask)
    inv_inpMask = cv2.morphologyEx(inv_inpMask, cv2.MORPH_CLOSE, kernel)
    inpMask_1 = cv2.bitwise_not(inv_inpMask)
    return inpMask_1

#evaluation metric, calculate the intersection over union value between two input binary masks
def calculateIOU(mask1, mask2):

    mask1Area = np.count_nonzero(mask1 == 0)  # Count the black pixels
    mask2Area = np.count_nonzero(mask2 == 0)  # Count the black pixels

    intersection = np.count_nonzero((mask1 == 0) & (mask2 == 0))  # Use binary AND to find the intersection of black pixels
    union = mask1Area + mask2Area - intersection
    iou = intersection / union
    return iou

def calculate_color_center_and_std(image, mask):
    # Convert the image to LAB color space for better color representation
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Remove the extra dimension from the mask
    mask = np.squeeze(mask)

    # Calculate color center and standard deviation for the sky region
    sky_pixels = lab_image[mask > 0]
    if sky_pixels.size == 0:
        # Avoid NaN propagation when the initial mask contains no sky pixels.
        return np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)

    sky_color_center = np.mean(sky_pixels, axis=0)
    sky_color_std = np.std(sky_pixels, axis=0)

    return sky_color_center, sky_color_std

def color_probability(color_center, color_std, pixel_color):
    beta = 50  # User-defined parameter
    diff = pixel_color - color_center
    color_std_sq = color_std * color_std
    if np.any(color_std_sq == 0):  # Check for division by zero
        probability = 0
    else:
        probability = np.exp(-np.sum(diff * diff / (beta * beta * color_std_sq)))
    return probability

def calculate_color_probability(image, mask, sky_color_center, sky_color_std):
    probabilities = np.zeros_like(mask, dtype=np.float32)
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            if mask[y, x] > 0:  # Sky region (white pixels)
                pixel_color = image[y, x]
                probabilities[y, x] = color_probability(sky_color_center, sky_color_std, pixel_color)
    return probabilities

def gradient_value_probability(gradient_img, T_min):
    G = np.clip(gradient_img, T_min, np.inf)
    return np.exp(-G)

def calculate_vertical_probability(image_height):
    r_values = np.arange(image_height)
    probabilities = np.exp(-(r_values / image_height) ** 2)
    return probabilities

def final_probability_map(color_probabilities, gradient_probabilities, vertical_probabilities, dilation_kernel_size=(5, 5)):
    # Combine the three probability models (you may use any weights based on your requirements)
    probability_map = color_probabilities * gradient_probabilities * vertical_probabilities

    # Apply dilation to filter out small noisy regions in the probability map
    dilated_map = cv2.dilate(probability_map, np.ones(dilation_kernel_size, dtype=np.uint8))

    # Perform close operation (dilate followed by erode) for further refinement
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, dilation_kernel_size)
    refined_map = cv2.morphologyEx(dilated_map, cv2.MORPH_CLOSE, close_kernel)

    return refined_map


def save_result_artifacts(image_path, qvga_image, predicted_mask, output_dir, output_prefix):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mask_path = output_dir / f"{output_prefix}-predicted-mask.png"
    overlay_path = output_dir / f"{output_prefix}-overlay.png"

    cv2.imwrite(str(mask_path), predicted_mask)

    overlay = qvga_image.copy()
    border_points = np.argmax(predicted_mask == 0, axis=0)
    for x, y in enumerate(border_points):
        if y < overlay.shape[0]:
            cv2.line(overlay, (x, y), (x, overlay.shape[0]), (0, 255, 0), 1)

    cv2.imwrite(str(overlay_path), overlay)

    print(f"Saved predicted mask to: {mask_path}")
    print(f"Saved skyline overlay to: {overlay_path}")


# ----------------------------Main function----------------------------

def sky_detection(image_path, solution_qvga, best_daytime_mask=None, display=False, output_dir=None, output_prefix=None):
    img = cv2.imread(image_path)           

    # Create the image pyramid for the original image
    image_pyramid = create_image_pyramid(img)
    # Choose the QVGA resolution image from the pyramid
    qvga_image = image_pyramid[-1]  # Choose the second to last image from the pyramid (VGA resolution)
    
    gradient_img = gradient_image(qvga_image)
    border_optimal = borderOptimisation(qvga_image, gradient_img)

    # Create the binary mask for the sky region
    if best_daytime_mask is not None:
        sky_mask = create_mask(border_optimal, qvga_image, best_daytime_mask)
    else:
        sky_mask = create_mask(border_optimal, qvga_image)
    
    postprocessed_mask = postprocessing(sky_mask)

    # Calculate color center and standard deviation for the sky and ground regions
    sky_color_center, sky_color_std = calculate_color_center_and_std(qvga_image, postprocessed_mask)
    
    # Calculate color probabilities
    color_probabilities = calculate_color_probability(qvga_image, postprocessed_mask, sky_color_center, sky_color_std)
    
    # Calculate gradient-value probabilities
    T_min = 5  # You can adjust this threshold as needed
    gradient_probabilities = gradient_value_probability(gradient_img, T_min)
    
    # Calculate vertical position probabilities
    vertical_probabilities = calculate_vertical_probability(qvga_image.shape[0])
    
    # Reshape vertical_probabilities to match the shape of color_probabilities
    vertical_probabilities = vertical_probabilities.reshape((-1, 1))
    
    # Generate the final probability map with refinements
    probability_map = final_probability_map(color_probabilities, gradient_probabilities, vertical_probabilities)
    
    # Normalize the probability map to the range 0-255 using valid pixels and handle NaN or inf values
    # Check if the probability map range is zero and assign a default value (128) in such cases
    if probability_map.max() == probability_map.min():
        normalized_probability_map = np.full_like(probability_map, 128)
    else:
        # Normalize the probability map to the range 0-255 using valid pixels and handle NaN or inf values
        with np.errstate(invalid='ignore'):
            normalized_probability_map = (probability_map - probability_map.min()) * (255.0 / (probability_map.max() - probability_map.min()))
    
    acc = calculateIOU(solution_qvga, normalized_probability_map)*100
    roundedAcc = round(acc, 4)
    if roundedAcc == 0.0:
        print("The image might not be a daytime image.")
    print("image : "+image_path)
    print("Accuracy : "+str(roundedAcc))
    print()

    if output_dir is not None and output_prefix is not None:
        save_result_artifacts(image_path, qvga_image, normalized_probability_map.astype(np.uint8), output_dir, output_prefix)

    if display:
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # Return the accuracy and the normalized probability map (sky mask)
    return roundedAcc, normalized_probability_map

def draw_skyline_on_image(image_path, best_daytime_mask):
    img = cv2.imread(image_path)

    # Create the image pyramid for the original image
    image_pyramid = create_image_pyramid(img)
    # Choose the QVGA resolution image from the original image
    qvga_image = image_pyramid[-1]

    # If the best_daytime_mask is None, use the postprocessed_mask directly
    if best_daytime_mask is None:
        # Process the image to obtain the nighttime mask
        nighttime_mask = create_mask(border_optimal, qvga_image)
        postprocessed_mask = postprocessing(nighttime_mask)
    else:
        # Post-process the best_daytime_mask for improved segmentation result
        postprocessed_mask = postprocessing(best_daytime_mask)

    # Find the border points of the skyline using the postprocessed mask
    border_optimal = np.argmax(postprocessed_mask == 0, axis=0)

    # Find the ground points (where the mask is white)
    ground_points = np.where(postprocessed_mask == 255)

    # Find the skyline points (where the mask is black and not part of the ground)
    skyline_points = [(x, y) for x, y in enumerate(border_optimal) if y < qvga_image.shape[0] and (x, y) not in zip(ground_points[1], ground_points[0])]

    # Draw the skyline on the copied image
    qvga_image_copy = qvga_image.copy()
    for x, y in skyline_points:
        cv2.line(qvga_image_copy, (x, y), (x, qvga_image.shape[0]), (0, 255, 0), 2)

    # Display the original image with the skyline line
    cv2.imshow("Original Image with Skyline Line", qvga_image_copy)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    
def process_subdirectory(parent_directory, mask_directory, user_input):
    # Load the corresponding mask file from the mask_directory
    mask_file_path = os.path.join(mask_directory, user_input + ".png")
    solutionmask = cv2.imread(mask_file_path)
    solutionmask = cv2.cvtColor(solutionmask, cv2.COLOR_BGR2GRAY)
    solution_pyramid = create_image_pyramid(solutionmask)
    solution_qvga = solution_pyramid[-1]

    # Initialize variables to keep track of the best accuracy and mask during daytime processing
    best_accuracy = 0.0
    best_daytime_mask = None
    best_image_path = None  # Initialize the best_image_path variable

    # Initialize a list to keep track of misclassified daytime images (to be treated as nighttime images)
    nighttime_images = []

    # Initialize a dictionary to store the dataset name as keys and a list of accuracy values as values
    dataset_accuracies = {}
    # Initialize a dictionary to store the dataset name as keys and the total number of images as values
    dataset_total_images = {}

    # Iterate over each subdirectory
    for subdirectory_name in os.listdir(parent_directory):
        # Check if the subdirectory name matches the user's input
        if subdirectory_name == user_input:
            # Create the full subdirectory path
            subdirectory_path = os.path.join(parent_directory, subdirectory_name)

            # Check if the path is a directory
            if os.path.isdir(subdirectory_path):
                total_images = get_number_of_images(subdirectory_path)
                dataset_total_images[subdirectory_name] = total_images
                print(f"Total images in the selected subdirectory: {total_images}")
                user_images_to_process = int(input("Enter the number of images you want to process: "))

                # Initialize variables to keep track of accuracy and total images for the dataset
                dataset_accuracy = 0.0
                total_images_processed = 0

                # Iterate over each file in the subdirectory
                for idx, file_name in enumerate(os.listdir(subdirectory_path)):
                    if idx >= user_images_to_process:
                        break
                    
                    file_path = os.path.join(subdirectory_path, file_name)
                    is_daytime = day_OR_night(file_path)  # Determine whether the image is daytime or nighttime

                    if is_daytime:
                        accuracy, daytime_mask = sky_detection(file_path, solution_qvga)

                        # Check if the accuracy is higher than the current best accuracy
                        if accuracy > best_accuracy:
                            best_accuracy = accuracy
                            best_daytime_mask = daytime_mask  # Store the best mask during daytime processing
                            best_image_path = file_path  # Store the corresponding image path with the best mask

                        # Check if the accuracy is 0.0, indicating misclassification as daytime
                        if accuracy == 0.0:
                            # Add the misclassified image to the nighttime group
                            nighttime_images.append(file_path)

                        # Accumulate accuracy and total images for the dataset
                        dataset_accuracy += accuracy
                        total_images_processed += 1

                # Calculate the average accuracy for the dataset
                # Calculate the average accuracy for the dataset
                if total_images_processed > 0:
                    average_accuracy = dataset_accuracy / total_images_processed
                else:
                    average_accuracy = 0.0

                # Check for NaN or invalid values and set average_accuracy to 0.0 in such cases
                if np.isnan(average_accuracy) or not np.isfinite(average_accuracy):
                    average_accuracy = 0.0

                # Store the average accuracy for the dataset in the dictionary
                dataset_accuracies[subdirectory_name] = average_accuracy

            else:
                print("Invalid subdirectory path.")

    # Use the best_daytime_mask to classify the nighttime images as belonging to the nighttime category
    if best_daytime_mask is not None:
        for file_path in nighttime_images:
            
            # Pass the best_daytime_mask to the sky_detection function for nighttime image processing
            sky_detection(file_path, solution_qvga, best_daytime_mask)
    else:
        print("No daytime mask available to process nighttime images.")

    return best_accuracy, best_daytime_mask, best_image_path, dataset_accuracies, dataset_total_images


def load_solution_mask(dataset_name):
    mask_path = DATA_DIR / "solution_mask" / f"{dataset_name}.png"
    solutionmask = cv2.imread(str(mask_path))
    solutionmask = cv2.cvtColor(solutionmask, cv2.COLOR_BGR2GRAY)
    solution_pyramid = create_image_pyramid(solutionmask)
    return solution_pyramid[-1]


def export_sample_results():
    sample_jobs = [
        ("623", "20120901_084151.jpg", "sample-623"),
        ("684", "20120603_004139.jpg", "sample-684"),
    ]

    output_dir = RESULTS_DIR / "samples"
    results = []

    for dataset_name, file_name, output_prefix in sample_jobs:
        image_path = DATA_DIR / "resources" / dataset_name / file_name
        solution_qvga = load_solution_mask(dataset_name)
        accuracy, _ = sky_detection(
            str(image_path),
            solution_qvga,
            display=False,
            output_dir=output_dir,
            output_prefix=output_prefix,
        )
        results.append((dataset_name, file_name, accuracy))

    return results

#----------------------------Run----------------------------

def main():
    if os.environ.get("SKY_DETECTION_EXPORT_SAMPLES") == "1":
        export_sample_results()
        return

    parent_directory = DATA_DIR / "resources"
    mask_directory = DATA_DIR / "solution_mask"

    # Only list dataset folders, not stray files.
    available_subdirectories = sorted(
        subdir.name for subdir in parent_directory.iterdir() if subdir.is_dir()
    )
    user_input = get_user_choice(available_subdirectories)

    best_accuracy, best_daytime_mask, best_image_path, dataset_accuracies, dataset_total_images = process_subdirectory(
        parent_directory, mask_directory, user_input
    )

    if best_image_path is not None:
        print("Best image path: " + str(best_image_path))
        print("Best accuracy: " + str(best_accuracy))
        draw_skyline_on_image(best_image_path, best_daytime_mask)
    else:
        print("No image available to draw the skyline.")

    for dataset_name, average_accuracy in dataset_accuracies.items():
        total_images = dataset_total_images.get(dataset_name, 0)
        print(f"Dataset: {dataset_name}, Average Accuracy: {average_accuracy:.4f}, Total Images: {total_images}")


if __name__ == "__main__":
    main()
