import numpy as np

def generate_star_image(shape, y_cen, x_cen, sigma, amplitude=1):
    """
    Generates a synthetic star image with a Gaussian profile.

    Args:
        shape (tuple): The shape of the image (height, width).
        y_cen (float): The y-coordinate of the star's center.
        x_cen (float): The x-coordinate of the star's center.
        sigma (float): The standard deviation of the Gaussian profile.
        amplitude (float): The peak brightness of the star.

    Returns:
        np.ndarray: A 2D numpy array representing the star image.
    """
    y, x = np.indices(shape)
    return amplitude * np.exp(-((x - x_cen)**2 + (y - y_cen)**2) / (2 * sigma**2))

def add_noise(image, noise_level):
    """
    Adds random noise to an image.

    Args:
        image (np.ndarray): The input image.
        noise_level (float): The standard deviation of the noise.

    Returns:
        np.ndarray: The image with added noise.
    """
    noise = np.random.normal(0, noise_level, image.shape)
    return image + noise
