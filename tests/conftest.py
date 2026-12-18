"""Datos sintéticos compartidos por las pruebas."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_reviews() -> pd.DataFrame:
    """Reseñas con duplicados, ausencias y procedencias distintas."""
    bestbuy = "http://reviews.bestbuy.com/1"
    amazon = "https://www.amazon.com/1"
    frame = pd.DataFrame(
        {
            "product_id": ["p1", "p1", "p1", "p2", "p2", "p2"],
            "product_name": ["Tablet", "Tablet", None, None, None, None],
            "recommended": ["TRUE", "TRUE", None, "FALSE", None, None],
            "source_urls": [bestbuy, bestbuy, amazon, amazon, "http://x.com", amazon],
            "review_text": [
                "Great  tablet",
                "great tablet ",
                "great tablet",
                "Does not work at all",
                None,
                "okay",
            ],
            "review_title": ["Nice", "nice", "Nice", None, "Bad", "Meh"],
            "username": ["ana", "Ana", "luis", "eva", "leo", "sol"],
        },
        dtype="string",
    )
    return frame.assign(
        rating=[5.0, 5.0, 4.0, 1.0, 2.0, np.nan],
        helpful_votes=[0.0, 0.0, np.nan, 10.0, 1.0, 1.0],
    )
