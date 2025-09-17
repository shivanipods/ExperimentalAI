import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add src to the python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from image_generator import generate_star_image, add_noise
from centroid import centroid_com, centroid_gaussian_fit, threshold_image

def test_centroid_algorithms_final():
    # Image and star parameters
    shape = (100, 100)
    true_centroid = (50.5, 50.5)
    sigma = 5
    amplitude = 100

    # Noise levels to test
    noise_levels = np.linspace(0, 50, 20)
    errors_com = []
    errors_gauss = []

    # Create directory for images if it doesn't exist
    if not os.path.exists('test_images_final'):
        os.makedirs('test_images_final')

    # Generate base image
    star_image = generate_star_image(shape, true_centroid[0], true_centroid[1], sigma, amplitude)

    for i, noise_level in enumerate(noise_levels):
        # Add noise
        noisy_image = add_noise(star_image, noise_level)

        # Apply threshold
        threshold = 3 * noise_level
        thresholded_image = threshold_image(noisy_image, threshold)

        # Compute centroid with center of mass
        computed_centroid_com = centroid_com(thresholded_image)
        error_com = np.sqrt((computed_centroid_com[0] - true_centroid[0])**2 + (computed_centroid_com[1] - true_centroid[1])**2)
        errors_com.append(error_com)

        # Compute centroid with Gaussian fit
        computed_centroid_gauss = centroid_gaussian_fit(thresholded_image)
        error_gauss = np.sqrt((computed_centroid_gauss[0] - true_centroid[0])**2 + (computed_centroid_gauss[1] - true_centroid[1])**2)
        errors_gauss.append(error_gauss)

        # Save image
        plt.figure()
        plt.imshow(thresholded_image, cmap='gray')
        plt.title(f'Final Thresholded Image (Noise: {noise_level:.2f})')
        plt.colorbar()
        image_path = f'test_images_final/noisy_star_{i:02d}.png'
        plt.savefig(image_path)
        plt.close()
        print(f"Saved image: {image_path}")


    # Plot error vs noise level
    plt.figure()
    plt.plot(noise_levels, errors_com, 'o-', label='Center of Mass (Thresholded)')
    plt.plot(noise_levels, errors_gauss, 's-', label='Gaussian Fit (Thresholded + Bounded)')
    plt.xlabel('Noise Level (std dev)')
    plt.ylabel('Centroid Error (pixels)')
    plt.title('Final Centroid Error vs. Noise Level')
    plt.legend()
    plt.grid(True)
    plt.savefig('error_comparison_final.png')
    plt.show()
    print("Saved plot: error_comparison_final.png")

if __name__ == '__main__':
    test_centroid_algorithms_final()
