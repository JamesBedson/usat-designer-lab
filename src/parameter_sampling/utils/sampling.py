# =============================================================================
# USAT Designer Lab - Sampling Utilities
# =============================================================================

# Miscellaneous imports
import numpy as np

# USAT Designer Lab imports
from parameter_sampling.constants.smpl import *

# USAT Designer Common import 
from usat_designer_common.constants.io import *

# =============================================================================

def get_random_x_lambda(config_section):
    formats         = config_section.get(DSN_SMPL_FORMAT_CHOICES)
    selected_format = np.random.choice(formats)

    if selected_format == DSN_XML_AMBISONICS:
        ambisonics_orders   = config_section.get(DSN_XML_AMBISONICS).get(DSN_SMPL_DISTRIBUTION_ARGS)
        selected_value      = np.random.choice(ambisonics_orders)

    elif selected_format == DSN_XML_SPEAKER_LAYOUT:
        layout_names        = config_section.get(DSN_XML_SPEAKER_LAYOUT).get(DSN_SMPL_DISTRIBUTION_ARGS)
        selected_value      = np.random.choice(layout_names)

    else:
        raise ValueError(f"Unsupported format: {selected_format}")

    return selected_format, selected_value


def get_y_i(distribution: str, args) -> float:
    distribution = distribution.lower()
    
    if distribution == "none":
        assert(isinstance(args, float) or isinstance(args, int))
        return args
    
    elif distribution == "uniform":
        low, high = args
        return np.random.uniform(low, high)

    elif distribution == "normal":
        mean, std   = args
        mean        = round(mean, 2)
        std         = round(std, 2)

        sample = -1
        while sample < 0:
            sample = round(np.random.normal(mean, std), 2)
        return sample

    elif distribution == "lognormal":
        mean, sigma = args
        return np.random.lognormal(mean, sigma)

    elif distribution == "beta":
        a, b = args
        return np.random.beta(a, b)

    elif distribution == "choice":
        return np.random.choice(args)

    else:
        raise ValueError(f"Unsupported distribution: {distribution}")