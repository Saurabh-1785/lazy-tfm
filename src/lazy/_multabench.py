# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""MulTaBench's regression and classification datasets and splits.

MulTaBench (Arazi et al. 2026, arXiv:2605.10616) is a benchmark of tables
with columns of text or images. Each dataset is a repository on the Hugging
Face Hub, ``multabench/<repo>``, that holds a typed ``data.parquet`` and,
for images, ``images-*.zip`` shards. :data:`DATASETS` pins all 80 datasets
(40 regression and 40 classification) to the commits that the ``multabench``
package 0.2.1 pins, with the target, the image column and the size its
``metadata.json`` states. :func:`lazy.datasets.load_dataset` loads them;
this module holds what is MulTaBench's own.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import pathlib
import shutil
import tempfile
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import model_selection

from lazy import _typing
from lazy.models import _ensemble

__all__ = ["DATASETS", "SIZES", "SPLITS", "Table", "check", "load", "split"]

_FOLDS, _REPEATS, _SEED = 3, 2, 42
_MAX_TRAIN, _MAX_TEST = 10_000, 5_000

SPLITS = _FOLDS * _REPEATS
"""MulTaBench's splits: split ``k`` is fold ``k % 3`` of repeat ``k // 3``."""

SIZES = ("10k", "full")
"""The sizes of a split: at most 10,000 training and 5,000 test rows, or all."""


@dataclasses.dataclass(frozen=True)
class Table:
    """One of MulTaBench's datasets.

    Attributes:
        repo: The repository under ``multabench/`` on the Hugging Face Hub.
        revision: Its pinned commit.
        target: The target column.
        image_column: The column of image paths; ``None`` for text only.
        n_rows: The number of rows.
        n_features: The number of feature columns, the target excluded.
        source: The page of the data's source, whose licence applies.
        n_classes: Number of classes for ``"classification"``, else ``None``.
    """

    repo: str
    revision: str
    target: str
    image_column: str | None
    n_rows: int
    n_features: int
    source: str
    n_classes: int | None = None

    @property
    def tier(self) -> str:
        """``"core"`` or ``"extended"``, MulTaBench's two sets."""
        return self.repo.split("-")[0]

    @property
    def modality(self) -> str:
        """``"image"`` if the dataset has an image column, else ``"text"``."""
        return "text" if self.image_column is None else "image"

    @property
    def task(self) -> Literal["regression", "classification"]:
        """``"classification"`` for ``-cls-`` tables, else ``"regression"``."""
        return "classification" if "-cls-" in self.repo else "regression"


# Read from each repository's metadata.json at its pinned commit; the
# commits are those of multabench 0.2.1's datasets/revisions.json, and the
# sources those of its MULTABENCH_SOURCES.
_TABLES = (
    Table(
        "extended-img-reg-airbnb-nyc",
        "a9c96f0e32ba1d086a79a3b550aad82128e3dfe6",
        "price",
        "listing photo",
        16_780,
        50,
        "https://www.kaggle.com/datasets/dominoweir/inside-airbnb-nyc",
    ),
    Table(
        "extended-text-reg-airbnb-seattle",
        "a8e1cae6ef69b5f220383502b4535942bb22948a",
        "price",
        None,
        3_818,
        65,
        "https://www.kaggle.com/datasets/airbnb/seattle",
    ),
    Table(
        "core-img-reg-amazon-bestseller",
        "25ca481b6b8b0b4f833b548b75b7f49bd77f542a",
        "price",
        "photo_url",
        3_488,
        5,
        "https://www.kaggle.com/datasets/amankumar20d/amazon-best-seller-all-departments-us",
    ),
    Table(
        "core-img-reg-amazon-packages",
        "e7b8971de32a83c3166bfef4d0bac13cc3489cf7",
        "Total Weight in Pounds",
        "Amazon bin",
        46_398,
        3,
        "https://www.kaggle.com/datasets/dhruvildave/amazon-bin-image-dataset",
    ),
    Table(
        "extended-text-reg-anime-planet",
        "41fe7288b71016e3fea85900a230f98b76eb0fc1",
        "Rating Score",
        None,
        14_391,
        14,
        "https://www.kaggle.com/datasets/hernan4444/animeplanet-recommendation-database-2020",
    ),
    Table(
        "core-text-reg-babies-prices",
        "6e7a295a70fd857c2fd205bb93e8c410b0adb2d8",
        "price",
        None,
        5_085,
        12,
        "http://pages.cs.wisc.edu/~anhai/data/784_data/baby_products/csv_files/babies_r_us.csv",
    ),
    Table(
        "core-text-reg-book-price",
        "e10d77f2241c8341f6d305e3bcdd9e663cab7c96",
        "Price in USD",
        None,
        4_989,
        8,
        "https://www.openml.org/search?type=data&id=46663",
    ),
    Table(
        "core-text-reg-book-readability",
        "cf2c716a4bea29d02d0d53bc341abee9f64c2276",
        "New Dale Chall Readability Formula",
        None,
        4_724,
        30,
        "https://www.kaggle.com/datasets/verracodeguacas/clear-corpus",
    ),
    Table(
        "extended-text-reg-chocolate-bar-ratings",
        "4756ba1340d0604cb7efef3a5d7cd3a58a8ec2e0",
        "Rating",
        None,
        1_795,
        8,
        "https://www.kaggle.com/datasets/rtatman/chocolate-bar-ratings",
    ),
    Table(
        "extended-img-reg-dvm-car",
        "84ceb91ad802748dcb3cb10049ef19c988d2d706",
        "Price",
        "Car Picture",
        100_000,
        16,
        "https://www.kaggle.com/datasets/osamasaifs/dvm-car-with-images",
    ),
    Table(
        "extended-text-reg-fifa22-wages",
        "c238c2ee11db4f3e16d1f244e27e109473713a46",
        "Wage in Euros",
        None,
        19_178,
        28,
        "https://www.openml.org/search?type=data&id=45012",
    ),
    Table(
        "extended-img-reg-flipkart-ratio",
        "b60d49c7704fc07c1ab7ad8f3b04998723c72333",
        "price_ratio",
        "id",
        60_900,
        4,
        "https://www.kaggle.com/datasets/kuchhbhi/stylish-product-image-dataset",
    ),
    Table(
        "extended-img-reg-goias-houses",
        "e88bc6908e79497e0e778abdf6a59fdc9a1dd0a4",
        "price",
        "department pic",
        9_830,
        75,
        "https://www.kaggle.com/datasets/carloseduardogo/apartment-prices-in-goinia-gois-brazil",
    ),
    Table(
        "core-img-reg-hnm-fashion",
        "971dd43f53cb97a3eecf23759559e95ecc94a134",
        "AvgConsumerAge",
        "ProductPic",
        104_072,
        14,
        "https://www.kaggle.com/datasets/odins0n/handm-dataset-128x128",
    ),
    Table(
        "extended-img-reg-kamernet-size",
        "bf64105505d11a35639535ac1ee8ec4a75b52a0c",
        "size",
        "room pic",
        1_638,
        25,
        "https://www.kaggle.com/datasets/amancapy/all-kamernet-rent-listings-w-photos-netherlands",
    ),
    Table(
        "core-img-reg-khaadi-clothes",
        "5b7d8b1a05672a6dc33ea674c552a3814f9af490",
        "Price",
        "img",
        400,
        4,
        "https://www.kaggle.com/datasets/usman8/khaadis-clothes-data-with-images",
    ),
    Table(
        "extended-img-reg-lahaina-auction",
        "8c1dc04993261c06ea0fc44b86cbfa6453208c60",
        "winning_bid",
        "file_name",
        968,
        9,
        "https://www.kaggle.com/datasets/quillen/artists-for-lahaina-2023",
    ),
    Table(
        "core-img-reg-letterboxd-movies",
        "19ddc49ea2df0176bee4fb05de4ef7a822925a3f",
        "rating",
        "poster",
        12_564,
        27,
        "https://www.kaggle.com/datasets/gsimonx37/letterboxd",
    ),
    Table(
        "core-img-reg-mango-mass",
        "6102371bbd0bc534bb0470da8960dd60c5aa1e86",
        "Mass(kg)",
        "Fruit No",
        546,
        3,
        "https://www.kaggle.com/datasets/mypapit/mangomassnet552-dataset",
    ),
    Table(
        "core-text-reg-mercari-marketplace",
        "aa6fabd3d877680dd50f45318ef649e592da5f02",
        "log_price",
        None,
        100_000,
        9,
        "https://www.openml.org/search?type=data&id=46660",
    ),
    Table(
        "core-img-reg-mkphoto-bots",
        "e47d4b7f5bc3c651d940d34a444ed42e225b6940",
        "TrustNZ_IDNNZ",
        "image",
        13_748,
        9,
        "https://www.kaggle.com/datasets/guardeec/mkphoto2023",
    ),
    Table(
        "core-text-reg-montgomery-salaries",
        "9ec74b0d3a3b1d5c031e1eee4612456996e3cf85",
        "current_annual_salary",
        None,
        9_228,
        11,
        "https://www.openml.org/search?type=data&id=42125",
    ),
    Table(
        "core-img-reg-painting-price",
        "ceba4484fc5c5feeac797d10968873432371a187",
        "price",
        "image_url",
        12_369,
        248,
        "https://www.kaggle.com/datasets/denozavrus/paintings-price-prediction",
    ),
    Table(
        "extended-text-reg-ramen-ratings",
        "b3a15685baae18e116096bf39811d42cb3ea2980",
        "Stars",
        None,
        4_105,
        4,
        "https://www.kaggle.com/datasets/ankanhore545/top-ramen-ratings-2022",
    ),
    Table(
        "extended-img-reg-romania-price",
        "b66c2106f3d0094d2c38f0593a7f5f4245f5af48",
        "price",
        "product pic",
        38_294,
        3,
        "https://www.kaggle.com/datasets/furduisorinoctavian/romanian-products-from-emag-and-flanco",
    ),
    Table(
        "core-text-reg-rotten-tomatoes",
        "910b0982f6698f10cacca7f1244973ee4a16340e",
        "RatingValue",
        None,
        7_158,
        15,
        "http://pages.cs.wisc.edu/~anhai/data/784_data/movies1/csv_files/rotten_tomatoes.csv",
    ),
    Table(
        "extended-img-reg-sao-paulo-houses",
        "eab2214b46806f38c69b972cba5de19145e674ff",
        "price",
        "property pic",
        23_432,
        30,
        "https://www.kaggle.com/datasets/rogerio/image-based-property-price-prediction-in-so-paulo",
    ),
    Table(
        "core-text-reg-scimagojr-impact",
        "6fae2fd821abd8c5b14655f5b3a7acea83bcb307",
        "H index",
        None,
        31_136,
        22,
        "https://www.scimagojr.com/journalrank.php?out=xls",
    ),
    Table(
        "extended-img-reg-socal-houses",
        "68d7bbf750e3459a010e799213f67df40e56ffe2",
        "price",
        "image_id",
        15_474,
        7,
        "https://www.kaggle.com/datasets/ted8080/house-prices-and-images-socal",
    ),
    Table(
        "extended-img-reg-tokopedia-weight",
        "87666f959932b08ea31a403a5632429656e8cb99",
        "weight",
        "product_image",
        1_197,
        16,
        "https://www.kaggle.com/datasets/nsmlehq/tokopedia-products-2025",
    ),
    Table(
        "extended-text-reg-used-car-pakistan",
        "0639f624c9ddfe9670b53f762a9a9bd3fc73dd10",
        "Price",
        None,
        72_655,
        9,
        "https://www.kaggle.com/datasets/mustafaimam/used-car-prices-in-pakistan-2021",
    ),
    Table(
        "extended-text-reg-used-car-saudi",
        "14fb452e3cd8df301ffba26984f376fc32b16b0e",
        "Price",
        None,
        8_035,
        12,
        "https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset",
    ),
    Table(
        "core-text-reg-vancouver-salaries",
        "5d23a36a52d46397edaa10ec1e8ce434175b1ac7",
        "remuneration",
        None,
        44_574,
        5,
        "https://opendata.vancouver.ca/api/records/1.0/download/?dataset=employee-remuneration-and-expenses-earning-over-75000&format=csv",
    ),
    Table(
        "core-text-reg-video-games-sales",
        "e96c33cb9b9e49b4fb66bcf782069fd3e46337cf",
        "Global_Sales",
        None,
        16_598,
        5,
        "https://www.kaggle.com/datasets/gregorut/videogamesales",
    ),
    Table(
        "extended-img-reg-watch-tier",
        "4857416f0a5e8fae5ba0c37dbc697808d553a177",
        "tier_premium",
        "watch",
        1_260,
        3,
        "https://www.kaggle.com/datasets/mathewkouch/a-dataset-of-watches",
    ),
    Table(
        "extended-text-reg-wikiliq-prices",
        "abc5016a2224b68b08ec0832d1f57f743a78cff6",
        "Price",
        None,
        12_569,
        12,
        "https://www.kaggle.com/datasets/limtis/wikiliq-dataset",
    ),
    Table(
        "extended-text-reg-wine-polish-market",
        "c317dc41a5d689f1e27cfaddef95d210d005682e",
        "price (PLN)",
        None,
        2_247,
        18,
        "https://www.kaggle.com/datasets/skamlo/wine-price-on-polish-market",
    ),
    Table(
        "extended-text-reg-wine-vivino-spain",
        "3d4a6362c600c25b1a18a08bc8918d62f70b3303",
        "Rating",
        None,
        8_650,
        7,
        "https://www.kaggle.com/datasets/joshuakalobbowles/vivino-wine-data",
    ),
    Table(
        "extended-img-reg-zepto-price",
        "f8d34ce8b5032bc44c85747247823943fdde5dbd",
        "Price",
        "Image",
        13_345,
        8,
        "https://www.kaggle.com/datasets/simpleaditya/zepto-products-dataset",
    ),
    Table(
        "core-text-reg-zomato-restaurants",
        "4b4ea5160a56768d607a7a4cf2253ff78fe865a1",
        "rate",
        None,
        41_665,
        15,
        "https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants",
    ),
    Table(
        "extended-text-cls-american-eagle-prices",
        "f88f6e84d97cbabd8dc6970698b7ed3cc846b1f5",
        "price",
        None,
        22_662,
        13,
        "https://www.openml.org/search?type=data&id=46656",
        n_classes=5,
    ),
    Table(
        "extended-text-cls-books-goodreads",
        "4526b20d4b81d14a1a55d965c5b7c27ede8da8e0",
        "Rating",
        None,
        3_967,
        14,
        "http://pages.cs.wisc.edu/~anhai/data/784_data/books2/csv_files/goodreads.csv",
        n_classes=3,
    ),
    Table(
        "extended-text-cls-box-office",
        "5b7e5c72ee622eca6b50a21b5d63f4b8961eb147",
        "revenue",
        None,
        7_408,
        19,
        "https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset",
        n_classes=5,
    ),
    Table(
        "extended-text-cls-california-prices",
        "81f01a8293a9e7bc985e7100dc8d0c1163dea4a9",
        "Sold_Price",
        None,
        37_951,
        39,
        "https://www.openml.org/search?type=data&id=46669",
        n_classes=2,
    ),
    Table(
        "core-img-cls-cbis-ddsm",
        "d11f6687107c50eb1a6f0913ad87c2cc36709932",
        "breast_density",
        "image file path",
        1_696,
        9,
        "https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset",
        n_classes=4,
    ),
    Table(
        "core-img-cls-celeb-attractiveness",
        "61b4ffb4e7f3e8d6e3d534c6e12712457ff0e365",
        "Attractive",
        "image_id",
        99_999,
        40,
        "https://www.kaggle.com/datasets/jessicali9530/celeba-dataset",
        n_classes=2,
    ),
    Table(
        "core-img-cls-chexpert",
        "926c52aac621708fe52ae0ce956f12e09e7f8a5a",
        "Cardiomegaly",
        "X-Ray Image",
        46_437,
        18,
        "https://www.kaggle.com/datasets/ashery/chexpert",
        n_classes=3,
    ),
    Table(
        "extended-text-cls-consumer-complaint",
        "d3dddfe494367a786051891cb4edb6a8c75cf4fa",
        "Company response to consumer",
        None,
        100_000,
        16,
        "https://www.kaggle.com/selener/consumer-complaint-database",
        n_classes=8,
    ),
    Table(
        "core-img-cls-csgo-skin",
        "ec848fb5913b80f24ded37664c2136b4aec2518a",
        "Price_Category",
        "Image Path",
        956,
        5,
        "https://figshare.com/articles/dataset/21454413",
        n_classes=10,
    ),
    Table(
        "core-text-cls-data-scientist-salary",
        "80e128ffe694237b6b6b65bba10b4ad8251a0a5f",
        "salary",
        None,
        15_841,
        6,
        "https://www.openml.org/search?type=data&id=46664",
        n_classes=6,
    ),
    Table(
        "core-text-cls-fake-job-posting",
        "5e9b376cdc42b2a54ec7023a8dd70069059c888e",
        "fraudulent",
        None,
        12_725,
        5,
        "https://www.openml.org/search?type=data&id=46655",
        n_classes=2,
    ),
    Table(
        "core-img-cls-flower-bouquets",
        "8ab994cc3d2713b0fa6ff73f9668b7f26c681a20",
        "girlfriend_rating",
        "image_name",
        600,
        5,
        "https://www.kaggle.com/datasets/samoilovmikhail/floral-bouquets-images-and-girlfriend-scores",
        n_classes=5,
    ),
    Table(
        "core-img-cls-glaucoma-smdg",
        "5b788486e4479325f7945cd1cd2668d45163e237",
        "types",
        "fundus",
        12_449,
        9,
        "https://www.kaggle.com/datasets/deathtrooper/multichannel-glaucoma-benchmark-dataset",
        n_classes=3,
    ),
    Table(
        "extended-img-cls-ham10000-lesion",
        "bbc8e59272e5e8bdfacb14583803ef46b4cf6731",
        "dx",
        "Lesion Image",
        7_470,
        4,
        "https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000",
        n_classes=7,
    ),
    Table(
        "core-img-cls-hateful-meme",
        "5cbfd9dc6ee9cd6478e1a2adc67802b04f239ce0",
        "label",
        "img",
        9_000,
        21,
        "https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset",
        n_classes=2,
    ),
    Table(
        "extended-img-cls-hearthstone-class",
        "1ebba1b261a9cac926bac998a82a443a110778c3",
        "cardClass",
        "Image Path",
        4_281,
        16,
        "https://figshare.com/articles/dataset/21454413",
        n_classes=11,
    ),
    Table(
        "core-img-cls-hubmap-hpa",
        "f1fcd58039ae698c39a3ae62f903e9e63b43a950",
        "age",
        "biopsy",
        12_581,
        7,
        "https://www.kaggle.com/datasets/miquel0/hubmaphba-tiled-dataset-512x512",
        n_classes=10,
    ),
    Table(
        "extended-text-cls-imdb-genre",
        "6a3425f5b16fb66939598475d58bf81c611c3bb8",
        "Genre",
        None,
        800,
        11,
        "https://www.openml.org/search?type=data&id=46667",
        n_classes=2,
    ),
    Table(
        "core-text-cls-jigsaw-toxicity",
        "e376c8428bebcd10c4366f0377f16de1c4c23845",
        "Is Toxic",
        None,
        100_000,
        31,
        "https://www.openml.org/search?type=data&id=46654",
        n_classes=2,
    ),
    Table(
        "core-img-cls-justin-instagram",
        "9080aa2fd62cc608a289afbdabeb08baa13cf72b",
        "username",
        "display_picture_url",
        10_319,
        7,
        "https://www.kaggle.com/datasets/aldiandyainf/which-justin-posted-that",
        n_classes=5,
    ),
    Table(
        "core-text-cls-kickstarter-funding",
        "4823a0268d8be89f4736d862cc36412189c94581",
        "Funding Status",
        None,
        86_502,
        9,
        "https://www.openml.org/search?type=data&id=46668",
        n_classes=2,
    ),
    Table(
        "extended-text-cls-korean-drama",
        "06614c227fa5ba8a2b6e7ac9297550de72a6d27f",
        "Score",
        None,
        1_647,
        9,
        "https://www.kaggle.com/datasets/noorrizki/top-korean-drama-list-1500",
        n_classes=10,
    ),
    Table(
        "core-img-cls-mammography-cmmd",
        "cb326fcc572b8f7d4378146c79d08f108a4ef1d4",
        "Classification",
        "Path",
        5_202,
        5,
        "https://www.kaggle.com/datasets/nguynththanhho/cmmd-mammography",
        n_classes=2,
    ),
    Table(
        "extended-text-cls-melbourne-airbnb",
        "b6998cf3915bf7e0449911891707d3dc624fc2c7",
        "price_label",
        None,
        18_316,
        88,
        "https://www.openml.org/search?type=data&id=46665",
        n_classes=10,
    ),
    Table(
        "core-text-cls-michelin-restaurants",
        "b8d1c811b98d3e2c3d14eced166e32828f8a7f98",
        "Award",
        None,
        18_843,
        11,
        "https://www.kaggle.com/datasets/ngshiheng/michelin-guide-restaurants-2021",
        n_classes=5,
    ),
    Table(
        "extended-img-cls-minecraft",
        "8206309dff9e4f5e172ea960fbe15911dd2cbc91",
        "target_mob",
        "screenshot_title",
        6_089,
        8,
        "https://www.kaggle.com/datasets/sqdartemy/minecraft-screenshots-dataset-with-features",
        n_classes=7,
    ),
    Table(
        "extended-text-cls-news-channel",
        "785311a3bd3dec4c51820f392afad94d90bef87e",
        "News Category",
        None,
        20_284,
        17,
        "https://www.openml.org/search?type=data&id=46652",
        n_classes=6,
    ),
    Table(
        "extended-img-cls-oasis-alzheimers",
        "6b7b82ff2c245180351f1422e3320eec04d8eb84",
        "is_demented",
        "ID",
        436,
        8,
        "https://www.kaggle.com/datasets/shreyanmohanty/oasis-alzheimers-detection-multi-class-dataset",
        n_classes=2,
    ),
    Table(
        "extended-text-cls-osha-injury",
        "9ccd5cef4f31764ecb7e550bf03a011279d2e226",
        "Task Assigned",
        None,
        4_847,
        16,
        "https://www.kaggle.com/ruqaiyaship/osha-accident-and-injury-data-1517",
        n_classes=2,
    ),
    Table(
        "extended-img-cls-pad-ufes-lesion",
        "819c23247e7ac6b294d4fa9ed5fc392209ac4f6d",
        "diagnostic",
        "img_id",
        1_641,
        22,
        "https://www.kaggle.com/datasets/mahdavi1202/skin-cancer",
        n_classes=6,
    ),
    Table(
        "core-img-cls-petfinder",
        "be8a8008e4ed5a3de7391b2b4f3a60b247d50cba",
        "AGE_BIN",
        "Pet Image",
        14_652,
        22,
        "https://www.kaggle.com/c/petfinder-adoption-prediction",
        n_classes=8,
    ),
    Table(
        "extended-img-cls-pinterest-popular",
        "455374c2d7f68027f00c4bbd852e433ad9aee5ac",
        "widely repinned",
        "pin",
        1_504,
        16,
        "https://www.kaggle.com/datasets/andreacombette/pinterest-analysis-using-nlp-and-image-analysis",
        n_classes=2,
    ),
    Table(
        "extended-img-cls-pokemon-height",
        "27f7fbd4b961ae8567b51eb6fe6ab017be426170",
        "height_category",
        "pokemon_image",
        1_077,
        32,
        "https://www.kaggle.com/datasets/divyanshusingh369/complete-pokemon-library-32k-images-and-csv",
        n_classes=10,
    ),
    Table(
        "core-text-cls-product-sentiment",
        "d5b055573bf145637c8514f7f50712597f9ce04f",
        "Sentiment",
        None,
        5_091,
        2,
        "https://www.openml.org/search?type=data&id=46651",
        n_classes=4,
    ),
    Table(
        "extended-img-cls-reddit-memes",
        "b16d8376054e542ee74c83f1b3de4bacff3c7494",
        "Category",
        "File Name",
        4_821,
        7,
        "https://www.kaggle.com/datasets/musadiqpashak/reddit-memes-dataset",
        n_classes=7,
    ),
    Table(
        "core-text-cls-spotify-genres",
        "e97feb3f63dd99d1650dd87de80110ac6c57663a",
        "track_genre",
        None,
        114_000,
        18,
        "https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset",
        n_classes=114,
    ),
    Table(
        "core-text-cls-us-accidents",
        "d1430ed9e36171244e4d16dc7d413bac8f752b33",
        "Severity",
        None,
        100_001,
        44,
        "https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents",
        n_classes=4,
    ),
    Table(
        "core-text-cls-wine-review",
        "e8d79f9dbb8e3082d2b54ef2680b6266880e0cfb",
        "variety",
        None,
        84_123,
        5,
        "https://www.openml.org/search?type=data&id=46653",
        n_classes=30,
    ),
    Table(
        "core-text-cls-women-clothing-review",
        "23946c2f5d1379a3a06cd13c30391d1e17358456",
        "Rating",
        None,
        18_788,
        10,
        "https://www.openml.org/search?type=data&id=46659",
        n_classes=5,
    ),
    Table(
        "core-img-cls-zooscan-zooplankton",
        "53ba8122e30fcea719b92bf6af45a110b614168b",
        "taxon_cat",
        "object_image",
        100_000,
        29,
        "https://www.kaggle.com/datasets/raghavdharwal/pelgass-bay-of-biscay-zooscan-zooplankton-dataset",
        n_classes=10,
    ),
)

DATASETS: dict[str, Table] = {
    # The repository's name without its tier and task: "book_price".
    table.repo.split("-cls-" if table.task == "classification" else "-reg-")[
        1
    ].replace("-", "_"): table
    for table in _TABLES
}
"""MulTaBench's 80 datasets (40 regression and 40 classification), by name."""


def check(fold: object, size: object) -> None:
    """Checks a split's options.

    Raises:
        ValueError: If ``fold`` is not an integer from 0 to 5, or ``size``
            is not one of :data:`SIZES`.
    """
    if not _ensemble.is_integer(fold) or not 0 <= fold < SPLITS:
        raise ValueError(
            f"fold must be an integer from 0 to {SPLITS - 1}: {fold=}"
        )
    if size not in SIZES:
        raise ValueError(f"size must be one of {SIZES}: {size=}")


def load(
    table: Table, root: pathlib.Path, *, images: bool
) -> tuple[pd.DataFrame, _typing.FloatArray | pd.Categorical, dict[str, str]]:
    """Downloads a dataset once and reads it.

    Args:
        table: The dataset.
        root: The directory to cache it under.
        images: Whether to download and extract the images, so that the
            image column holds the paths of their files.

    Returns:
        The features, the target (float64 for regression or an unordered
        :class:`pandas.Categorical` for classification), and the modality
        of each column of text or images. Without the images, the image
        column holds names within the dataset, and is not among the
        modalities.

    Raises:
        ImportError: If pyarrow, which reads the parquet table, is missing.
        OSError: If a download fails.
    """
    # Absolute, so the image paths hold wherever the frame is used.
    folder = (root / "multabench" / f"{table.repo}@{table.revision}").resolve()
    frame = _read(table, folder)
    raw_target = frame.pop(table.target)
    y: _typing.FloatArray | pd.Categorical = (
        pd.Categorical(raw_target, ordered=False).remove_unused_categories()
        if table.task == "classification"
        else raw_target.to_numpy(dtype=np.float64)
    )
    image_column = table.image_column if images else None
    if image_column is not None:
        _extract_images(table, folder)
        # The paths are relative to the repository, as "images/<file>"; a
        # missing image stays missing.
        frame[image_column] = f"{folder.as_posix()}/" + frame[
            image_column
        ].astype("string")
    found = modalities(frame, image_column)
    if image_column is None and table.image_column is not None:
        found.pop(table.image_column, None)
    return frame, y, found


def modalities(frame: pd.DataFrame, image_column: str | None) -> dict[str, str]:
    """The columns of text or images, as MulTaBench types them.

    The image column is ``"image"``. A column that is not numeric, bool,
    a date or a category is ``"text"``.

    Args:
        frame: The features.
        image_column: The column of image paths, or ``None``.

    Returns:
        Column name -> ``"text"`` or ``"image"``, in the columns' order.
    """
    types = pd.api.types
    found = {}
    for column in frame.columns:
        values = frame[column]
        if column == image_column:
            found[column] = "image"
        elif not (
            types.is_numeric_dtype(values)
            or types.is_bool_dtype(values)
            or types.is_datetime64_any_dtype(values)
            or isinstance(values.dtype, pd.CategoricalDtype)
        ):
            found[column] = "text"
    return found


def split(  # noqa: GS030 - scikit-learn's y.
    n_rows: int,
    fold: int,
    size: str,
    *,
    y: npt.ArrayLike | None = None,
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """MulTaBench's split of a dataset, as row positions.

    Split ``fold`` is fold ``fold % 3`` of repeat ``fold // 3`` of a 3-fold
    split, repeated twice with seed 42. For classification (when ``y`` is
    given and every class has at least 3 rows), the outer folds are
    stratified. With ``"10k"``, its training and test rows are then cut to
    10,000 and 5,000 with seed ``42 + fold`` (stratified when ``y`` is
    given and every class on that side has at least 2 rows). This is
    TabArena's scheme, as ``multabench.get_split`` 0.2.1 applies it.

    Args:
        n_rows: The number of rows.
        fold: The split, from 0 to 5.
        size: ``"10k"`` or ``"full"``.
        y: Optional class labels for stratified classification splits.

    Returns:
        The sorted positions of the training rows and of the test rows.
    """
    y_arr = None if y is None else np.asarray(y)
    if y_arr is not None and _class_stats(y_arr)[0] >= _FOLDS:
        folds: Any = model_selection.RepeatedStratifiedKFold(
            n_splits=_FOLDS, n_repeats=_REPEATS, random_state=_SEED
        )
    else:
        folds = model_selection.RepeatedKFold(
            n_splits=_FOLDS, n_repeats=_REPEATS, random_state=_SEED
        )
    train, test = list(folds.split(np.zeros(n_rows), y_arr))[fold]
    if size == "10k":
        train = _cap(train, _MAX_TRAIN, _SEED + fold, y=y_arr)
        test = _cap(test, _MAX_TEST, _SEED + fold, y=y_arr)
    return np.sort(train), np.sort(test)


def _cap(
    rows: _typing.IntArray,
    size: int,
    seed: int,
    *,
    y: np.ndarray[Any, Any] | None = None,
) -> _typing.IntArray:
    """At most ``size`` of ``rows``, drawn as MulTaBench draws them."""
    if len(rows) <= size:
        return rows
    stratify = None
    if y is not None:
        min_count, n_classes = _class_stats(y[rows])
        if (
            min_count >= 2
            and size >= n_classes
            and len(rows) - size >= n_classes
        ):
            stratify = y[rows]
    kept, _ = model_selection.train_test_split(
        rows, train_size=size, random_state=seed, stratify=stratify
    )
    return np.asarray(kept)


def _class_stats(y: np.ndarray[Any, Any]) -> tuple[int, int]:
    """Smallest class count and number of distinct classes in ``y``."""
    if y.size == 0 or bool(pd.isna(y).any()):
        return 0, 0
    _, counts = np.unique(y, return_counts=True)
    return int(counts.min()), int(counts.size)


def _read(table: Table, folder: pathlib.Path) -> pd.DataFrame:
    """The table of a dataset, downloaded once; missing text is ``NaN``.

    Raises:
        ImportError: If pyarrow is missing.
    """
    try:
        import pyarrow as pa  # noqa: F401, PLC0415 - only to name the extra.
    except ImportError as error:
        if (error.name or "").partition(".")[0] != "pyarrow":
            raise  # pyarrow is there, but something it imports is not.
        raise ImportError(
            "MulTaBench's tables are parquet files, which pyarrow reads:"
            " pip install 'lazy-tfm[multabench]'"
        ) from error
    path = folder / "data.parquet"
    if not path.is_file():
        _fetch(table, folder, "data.parquet")
    frame = pd.read_parquet(path)
    for column in frame.columns:
        if frame[column].dtype == object:
            # Parquet reads a missing string as None; MulTaBench reads NaN.
            frame[column] = frame[column].where(frame[column].notna(), np.nan)
    return frame


def _extract_images(table: Table, folder: pathlib.Path) -> None:
    """Downloads a dataset's image shards and extracts them, once.

    Each shard is downloaded into a temporary directory beside the images,
    extracted and deleted before the next, so that the extra disk it
    takes is one shard's.
    """
    images = folder / "images"
    if images.is_dir():
        return
    import huggingface_hub  # noqa: PLC0415 - kept out of `import lazy`.

    files = huggingface_hub.HfApi().list_repo_files(
        f"multabench/{table.repo}",
        repo_type="dataset",
        revision=table.revision,
    )
    shards = sorted(f for f in files if fnmatch.fnmatch(f, "images-*.zip"))
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        scratch_path = pathlib.Path(scratch)
        for name in shards:
            shard = _fetch(table, scratch_path, name)
            shutil.unpack_archive(shard, scratch_path / "extracted", "zip")
            shard.unlink()
        extracted = scratch_path / "extracted" / "images"
        if not extracted.is_dir():
            raise OSError(
                f"multabench/{table.repo} at {table.revision} has no"
                f" images/ folder in its {len(shards)} image shards"
            )
        # One rename, so a cut-off extraction never looks complete.
        try:
            extracted.rename(images)
        except OSError:
            if not images.is_dir():  # Not another process's extraction.
                raise


def _fetch(table: Table, folder: pathlib.Path, filename: str) -> pathlib.Path:
    """Downloads one file of a dataset's repository, at its pinned commit."""
    import huggingface_hub  # noqa: PLC0415 - kept out of `import lazy`.

    return pathlib.Path(
        huggingface_hub.hf_hub_download(
            repo_id=f"multabench/{table.repo}",
            filename=filename,
            repo_type="dataset",
            revision=table.revision,
            local_dir=folder,
        )
    )
