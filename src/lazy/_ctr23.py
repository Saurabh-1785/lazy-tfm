# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""OpenML-CTR23's regression tasks.

OpenML-CTR23 (Fischer et al. 2023) is a curated suite of 35 regression
tasks: OpenML study 353. Each task fixes 10-fold splits, repeated 10 times
for the 5 tasks under 1,000 rows. :data:`TASKS` pins them.
"""

from __future__ import annotations

from lazy import _openml_tasks

__all__ = ["TASKS"]

# Read from each task's OpenML record; the licenses are those OpenML states
# for each dataset, and the checksums and sizes are those of the split files.
TASKS: dict[str, _openml_tasks.Task] = {
    "abalone": _openml_tasks.Task(
        task_id=361234,
        data_id=44956,
        target="rings",
        n_rows=4_177,
        n_features=8,
        description=(
            "Ages of abalone, as counts of shell rings, from measurements"
        ),
        license="CC BY 4.0",
        sha256=(
            "bc6916615a72d37e5147fa3872b577774536f4effb258fc7333bf0f1a961f5f2"
        ),
        size=611_409,
        folds=10,
        repeats=1,
    ),
    "airfoil_self_noise": _openml_tasks.Task(
        task_id=361235,
        data_id=44957,
        target="sound_pressure",
        n_rows=1_503,
        n_features=5,
        description="Sound pressure of NACA airfoils in a wind tunnel",
        license="CC BY 4.0",
        sha256=(
            "3e340fc2126471fbad7f530027b0acad4add46180fa6cb6c3d2b784dd596819a"
        ),
        size=212_994,
        folds=10,
        repeats=1,
    ),
    "auction_verification": _openml_tasks.Task(
        task_id=361236,
        data_id=44958,
        target="verification.time",
        n_rows=2_043,
        n_features=7,
        description="Times to verify simulated spectrum auctions",
        license="CC BY 4.0",
        sha256=(
            "e0cad03b12a1a12d9d81877357311d2f43f58302e858fd15a9cca860be96ed5f"
        ),
        size=293_456,
        folds=10,
        repeats=1,
        parser="liac-arff",
    ),
    "brazilian_houses": _openml_tasks.Task(
        task_id=361267,
        data_id=44990,
        target="total",
        n_rows=10_692,
        n_features=9,
        description="Total monthly costs of homes to rent in Brazil",
        license="CC0",
        sha256=(
            "25780d996a0d786159c4c790ffd5ae5004819afc3ee6b92c8807767ba18b7edf"
        ),
        size=1_589_073,
        folds=10,
        repeats=1,
        parser="liac-arff",
    ),
    "california_housing": _openml_tasks.Task(
        task_id=361255,
        data_id=44977,
        target="medianHouseValue",
        n_rows=20_640,
        n_features=8,
        description="Median house values of California block groups",
        license="Public",
        sha256=(
            "9f9c96fc2e1c16e4431bd7660aafbf011a791af6caaedead5e7d84f842f048f2"
        ),
        size=3_170_807,
        folds=10,
        repeats=1,
    ),
    "cars": _openml_tasks.Task(
        task_id=361622,
        data_id=44994,
        target="Price",
        n_rows=804,
        n_features=17,
        description="Prices of used cars",
        license="Public",
        sha256=(
            "0950062f90458f97f8b75b6403d8c8143d57f17bfa61c9e9f8ff4db08993255b"
        ),
        size=1_106_693,
        folds=10,
        repeats=10,
    ),
    "concrete_compressive_strength": _openml_tasks.Task(
        task_id=361237,
        data_id=44959,
        target="strength",
        n_rows=1_030,
        n_features=8,
        description="Compressive strength of concrete from its mixture and age",
        license="CC BY 4.0",
        sha256=(
            "f38ae897f55ddd13ce89f359501297ffc772ae9fcdf3dc77b065637f4f1314a0"
        ),
        size=142_528,
        folds=10,
        repeats=1,
    ),
    "cps88wages": _openml_tasks.Task(
        task_id=361261,
        data_id=44984,
        target="wage",
        n_rows=28_155,
        n_features=6,
        description=(
            "Weekly wages of US men, from the 1988 Current Population Survey"
        ),
        license="Public",
        sha256=(
            "64450ee172ee314d512739340f55e470b0a0a6bcf5270141ceee6b00c0736e10"
        ),
        size=4_365_684,
        folds=10,
        repeats=1,
    ),
    "cpu_activity": _openml_tasks.Task(
        task_id=361256,
        data_id=44978,
        target="usr",
        n_rows=8_192,
        n_features=21,
        description="Share of CPU time in user mode, from system activity",
        license="Public",
        sha256=(
            "ed7d8acaecea555967876a883501273991c3014e9bb5bb3a6fc0037a16f23b40"
        ),
        size=1_209_649,
        folds=10,
        repeats=1,
    ),
    "diamonds": _openml_tasks.Task(
        task_id=361257,
        data_id=44979,
        target="price",
        n_rows=53_940,
        n_features=9,
        description="Prices of round-cut diamonds, from ggplot2",
        license="Public",
        sha256=(
            "283d4b42890169a00d36d863992da387bb5cd2d88320271ed89cde4b56b29299"
        ),
        size=8_465_497,
        folds=10,
        repeats=1,
    ),
    "energy_efficiency": _openml_tasks.Task(
        task_id=361617,
        data_id=44960,
        target="heating_load",
        n_rows=768,
        n_features=8,
        description="Heating loads of simulated buildings",
        license="CC BY 4.0",
        sha256=(
            "ceeed49ce4cfc7c08287f0fe9127029e497dce680f82904f915eabe8ad756e5a"
        ),
        size=1_056_666,
        folds=10,
        repeats=10,
    ),
    "fifa": _openml_tasks.Task(
        task_id=361272,
        data_id=45012,
        target="wage_eur",
        n_rows=19_178,
        n_features=28,
        description="Wages of FIFA football players, in euros",
        license="CC0",
        sha256=(
            "6cc8bc0f792bdc003887e235ae774ddc210763dd7473257f834df1b4a58cc1bf"
        ),
        size=2_938_335,
        folds=10,
        repeats=1,
    ),
    "forest_fires": _openml_tasks.Task(
        task_id=361618,
        data_id=44962,
        target="area",
        n_rows=517,
        n_features=12,
        description="Burned areas of forest fires in Portugal",
        license="CC BY 4.0",
        sha256=(
            "ec7b21b4ee6c3c268fbbbb1b84a254c33d49220e745d21d07a44719e7a58aad2"
        ),
        size=707_771,
        folds=10,
        repeats=10,
    ),
    "fps_benchmark": _openml_tasks.Task(
        task_id=361268,
        data_id=44992,
        target="FPS",
        n_rows=24_624,
        n_features=43,
        description="Frames per second of video games on PC hardware",
        license="CC BY",
        sha256=(
            "7c0b00cef46f8096809afb6a906502b596367e7b7c1fc107033721c41768e9e3"
        ),
        size=3_804_258,
        folds=10,
        repeats=1,
        parser="liac-arff",
    ),
    "geographical_origin_of_music": _openml_tasks.Task(
        task_id=361243,
        data_id=44965,
        target="latitude",
        n_rows=1_059,
        n_features=116,
        description="Latitudes of the origins of traditional music tracks",
        license="CC BY 4.0",
        sha256=(
            "1a15788aa588d73b4bb60b344f4951e54637a179e85882b005ebfca43e949c67"
        ),
        size=146_848,
        folds=10,
        repeats=1,
    ),
    "grid_stability": _openml_tasks.Task(
        task_id=361251,
        data_id=44973,
        target="stab",
        n_rows=10_000,
        n_features=12,
        description="Stability of a simulated four-node electrical grid",
        license="CC BY 4.0",
        sha256=(
            "3f1dbb7a65f4b45c8b48c166d658b7bbbf18fd2cc2e15fd103fc1c5aa7fd4712"
        ),
        size=1_479_043,
        folds=10,
        repeats=1,
    ),
    "health_insurance": _openml_tasks.Task(
        task_id=361269,
        data_id=44993,
        target="whrswk",
        n_rows=22_272,
        n_features=11,
        description=(
            "Weekly hours worked by US wives, with their health insurance"
        ),
        license="GPL (>= 2)",
        sha256=(
            "cf48472994726f645f17bd41cc1083624d0278cad046c64bd77051ab4ef19cad"
        ),
        size=3_430_293,
        folds=10,
        repeats=1,
    ),
    "kin8nm": _openml_tasks.Task(
        task_id=361258,
        data_id=44980,
        target="y",
        n_rows=8_192,
        n_features=8,
        description=(
            "Distance of a simulated 8-link robot arm's end from a target"
        ),
        license="Public",
        sha256=(
            "3248bed8fa404345476ea675a45e87c31104ef6f4698e16ddc0a17184f471bd7"
        ),
        size=1_209_643,
        folds=10,
        repeats=1,
    ),
    "kings_county": _openml_tasks.Task(
        task_id=361266,
        data_id=44989,
        target="price",
        n_rows=21_613,
        n_features=21,
        description="Sale prices of houses in King County, Washington",
        license="CC0",
        sha256=(
            "e445dd8263c5c05c1de87115a401ec1cf4f033f2e0006f6f3a33e460fef6095b"
        ),
        size=3_325_508,
        folds=10,
        repeats=1,
        parser="liac-arff",
    ),
    "miami_housing": _openml_tasks.Task(
        task_id=361260,
        data_id=44983,
        target="SALE_PRC",
        n_rows=13_932,
        n_features=15,
        description="Sale prices of single-family homes in Miami, 2016",
        license="CC0",
        sha256=(
            "9aabc1812438977f4ea07a8388fc53dae3244c6c2979ff61c858720e80090d6e"
        ),
        size=2_104_230,
        folds=10,
        repeats=1,
    ),
    "moneyball": _openml_tasks.Task(
        task_id=361616,
        data_id=41021,
        target="RS",
        n_rows=1_232,
        n_features=14,
        description="Runs scored by baseball teams in a season",
        license="Public",
        sha256=(
            "2d0a0297085b3752c90a30063acd9181824db65ec8899b94867f94370a86e717"
        ),
        size=172_606,
        folds=10,
        repeats=1,
        parser="liac-arff",
    ),
    "naval_propulsion_plant": _openml_tasks.Task(
        task_id=361247,
        data_id=44969,
        target="gt_compressor_decay_state_coefficient",
        n_rows=11_934,
        n_features=14,
        description="Compressor decay of a simulated naval gas turbine",
        license="CC BY 4.0",
        sha256=(
            "07a69cf82f2c6315ba42a9e8dbc3f63b9f6f2ad505f1f936311aa84b2b92ab3d"
        ),
        size=1_786_557,
        folds=10,
        repeats=1,
    ),
    "physiochemical_protein": _openml_tasks.Task(
        task_id=361241,
        data_id=44963,
        target="RMSD",
        n_rows=45_730,
        n_features=9,
        description="Deviation of protein tertiary structures, from CASP 5-9",
        license="CC BY 4.0",
        sha256=(
            "2964ca7773d86df227b08620924003329edc9b951a0fb05e8b76760e4d3f50b6"
        ),
        size=7_160_121,
        folds=10,
        repeats=1,
    ),
    "pumadyn32nh": _openml_tasks.Task(
        task_id=361259,
        data_id=44981,
        target="thetadd6",
        n_rows=8_192,
        n_features=32,
        description=(
            "Angular acceleration of a link of a simulated Puma 560 arm"
        ),
        license="Public",
        sha256=(
            "586549dfa6b53fbaf4c6fdc01aaf9ba1b25df90f79d60e34245cb8f5444aaa59"
        ),
        size=1_209_648,
        folds=10,
        repeats=1,
    ),
    "qsar_fish_toxicity": _openml_tasks.Task(
        task_id=361621,
        data_id=44970,
        target="LC50",
        n_rows=908,
        n_features=6,
        description="Acute toxicity of chemicals to fathead minnows",
        license="CC BY 4.0",
        sha256=(
            "0ec877b6affe88c590449a2252608b74854b3890e3e3d2e14125ca8ec5f97976"
        ),
        size=1_251_267,
        folds=10,
        repeats=10,
    ),
    "red_wine": _openml_tasks.Task(
        task_id=361250,
        data_id=44972,
        target="quality",
        n_rows=1_599,
        n_features=11,
        description="Quality scores of red Portuguese wines",
        license="CC BY 4.0",
        sha256=(
            "92fce9051e060fe70e508061a2628f3876370c0920e5dbf317ea38e9f1f968b0"
        ),
        size=227_288,
        folds=10,
        repeats=1,
    ),
    "sarcos": _openml_tasks.Task(
        task_id=361254,
        data_id=44976,
        target="V22",
        n_rows=48_933,
        n_features=21,
        description=(
            "Torque of a robot arm's joint from its positions and motions"
        ),
        license="Public",
        sha256=(
            "ce551a62c83ab2af6091c5dc8afd819a8debe4bf437ab4ac6a0a17a4efb3ab6b"
        ),
        size=7_669_382,
        folds=10,
        repeats=1,
    ),
    "socmob": _openml_tasks.Task(
        task_id=361264,
        data_id=44987,
        target="counts_for_sons_current_occupation",
        n_rows=1_156,
        n_features=5,
        description=(
            "Counts of sons by their own and their fathers' occupations"
        ),
        license="Non-commercial scholarly and teaching purposes.",
        sha256=(
            "f9b3779ee3786e1ee1598d19ee52cd34e7ee137dc6d8340e780fa8fc2777284b"
        ),
        size=161_279,
        folds=10,
        repeats=1,
    ),
    "solar_flare": _openml_tasks.Task(
        task_id=361244,
        data_id=44966,
        target="c_class_flares",
        n_rows=1_066,
        n_features=10,
        description="Counts of C-class flares of sunspot groups in 24 hours",
        license="CC BY 4.0",
        sha256=(
            "a1dc54b092485ede1b493f94e963e1ba4995f15998aec0f26c78696bab7832c9"
        ),
        size=147_874,
        folds=10,
        repeats=1,
        parser="liac-arff",
    ),
    "space_ga": _openml_tasks.Task(
        task_id=361623,
        data_id=45402,
        target="ln_votes_pop",
        n_rows=3_107,
        n_features=6,
        description="Log share of US county populations that voted in 1980",
        license="Public",
        sha256=(
            "1452d0937bd4f3a56578ba20ff454ef815d260289566bd7b660d26edaf7ed4ae"
        ),
        size=451_980,
        folds=10,
        repeats=1,
    ),
    "student_performance_por": _openml_tasks.Task(
        task_id=361619,
        data_id=44967,
        target="G3",
        n_rows=649,
        n_features=30,
        description="Final Portuguese grades of secondary-school students",
        license="CC BY 4.0",
        sha256=(
            "ff40cf66a1d57f9e48d640742e838d8f31aebb6b9f135fed27755a31ec8daa62"
        ),
        size=891_262,
        folds=10,
        repeats=10,
    ),
    "superconductivity": _openml_tasks.Task(
        task_id=361242,
        data_id=44964,
        target="critical_temp",
        n_rows=21_263,
        n_features=81,
        description="Critical temperatures of superconductors",
        license="CC BY 4.0",
        sha256=(
            "9a4af8203ec0c43d27a888693e588d9d09ae94c6a8015ef56676643981b7d381"
        ),
        size=3_269_863,
        folds=10,
        repeats=1,
    ),
    "video_transcoding": _openml_tasks.Task(
        task_id=361252,
        data_id=44974,
        target="utime",
        n_rows=68_784,
        n_features=18,
        description="Times to transcode videos",
        license="CC BY 4.0",
        sha256=(
            "6a2b15d6d59255c02205222e68dafd1baba0e25640aff770047e315da369d003"
        ),
        size=10_825_702,
        folds=10,
        repeats=1,
    ),
    "wave_energy": _openml_tasks.Task(
        task_id=361253,
        data_id=44975,
        target="energy_total",
        n_rows=72_000,
        n_features=48,
        description="Total power of simulated farms of wave energy converters",
        license="CC BY 4.0",
        sha256=(
            "4de7f3cb1eb9094b704d51c24e013e013a29cbf84744ebcf29324e4c7466660e"
        ),
        size=11_337_040,
        folds=10,
        repeats=1,
    ),
    "white_wine": _openml_tasks.Task(
        task_id=361249,
        data_id=44971,
        target="quality",
        n_rows=4_898,
        n_features=11,
        description="Quality scores of white Portuguese wines",
        license="CC BY 4.0",
        sha256=(
            "7362611ccd3bf5987a4da5564c9407637b4442aac4428e4008fe776505595b2a"
        ),
        size=718_841,
        folds=10,
        repeats=1,
    ),
}
"""OpenML-CTR23's 35 regression tasks, by the name lazy gives them."""
