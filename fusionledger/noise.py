def process_noise(seconds, motion):
    q = motion.spectral_density
    cross = q * seconds**2 / 2
    return ((q * seconds**3 / 3, cross), (cross, q * seconds))
