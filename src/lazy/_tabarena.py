# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabArena's regression and classification tasks.

TabArena (Erickson et al. 2025, arXiv:2506.16791) is a living benchmark of
tabular models. :data:`TASKS` pins all 51 tasks (13 regression and 38
classification) of its v0.1 suite, OpenML study 457. Each task's split file
holds 10 repeats of 3 folds; TabArena uses all 10 repeats for a task under
2,500 rows and the first 3 otherwise.
"""

from __future__ import annotations

from typing import Any

from lazy import _openml_tasks

__all__ = ["CITATION", "NAME", "PREFIX", "TASKS"]

PREFIX = "tabarena"
"""The prefix of the suite's names in :func:`lazy.datasets.load_dataset`."""
NAME = "TabArena"
"""The suite's name."""
CITATION = (
    "Erickson et al. 2025, TabArena: A Living Benchmark for Machine Learning"
    " on Tabular Data, NeurIPS, arXiv:2506.16791"
)
"""The reference to cite when using the suite."""


def _task(**fields: Any) -> _openml_tasks.Task:
    """A task, with the folds and repeats that TabArena uses for it."""
    repeats = 10 if fields["n_rows"] < 2_500 else 3
    return _openml_tasks.Task(folds=3, repeats=repeats, **fields)


# Read from TabArena's curated metadata at autogluon/tabarena ec893f4
# (curated_tabarena_dataset_metadata.csv), whose repeats per task follow
# _task's rule, and checked against each task's OpenML record; the
# checksums and sizes are those of the split files.
TASKS: dict[str, _openml_tasks.Task] = {
    "airfoil_self_noise": _task(
        task_id=363612,
        data_id=46904,
        target="scaled-sound-pressure",
        n_rows=1_503,
        n_features=5,
        description="Sound pressure of NACA airfoils in a wind tunnel",
        license="CC BY 4.0",
        sha256=(
            "266eb71df63f999f5eb67967aa347932d51dba412e2a7930f09c1233829a450a"
        ),
        size=628_167,
        parser="liac-arff",
    ),
    "used_fiat_500": _task(
        task_id=363615,
        data_id=46907,
        target="price",
        n_rows=1_538,
        n_features=7,
        description="Prices of used Fiat 500 cars in Italy",
        license="CC0",
        sha256=(
            "b32663476ec1c81af3acd74ca0a7da597d660ad28cbabb14a12dbaeeeed86539"
        ),
        size=643_581,
    ),
    "concrete_compressive_strength": _task(
        task_id=363625,
        data_id=46917,
        target="ConcreteCompressiveStrength",
        n_rows=1_030,
        n_features=8,
        description="Compressive strength of concrete from its mixture and age",
        license="CC BY 4.0",
        sha256=(
            "3f3a17de4d19bade7466313cd803f7a0f6c750dc9d54e4e77d183846b4b70a0f"
        ),
        size=420_058,
    ),
    "diamonds": _task(
        task_id=363631,
        data_id=46923,
        target="price",
        n_rows=53_940,
        n_features=9,
        description="Prices of round-cut diamonds, from ggplot2",
        license="MIT",
        sha256=(
            "1c6787392a313464d7715581f6edf94457b631cca24d37e7188edcf66f424853"
        ),
        size=25_018_637,
    ),
    "food_delivery_time": _task(
        task_id=363672,
        data_id=46928,
        target="Time_taken(min)",
        n_rows=45_451,
        n_features=9,
        description="Times taken to deliver food orders in India",
        license="DbCL v1.0",
        sha256=(
            "7be430ab221f2b7e5bacf3ab91b2a48cd7d3722295b9315927e63ac6b5eeb285"
        ),
        size=21_028_817,
    ),
    "healthcare_insurance_expenses": _task(
        task_id=363675,
        data_id=46931,
        target="charges",
        n_rows=1_338,
        n_features=6,
        description="Medical insurance charges of US individuals",
        license="DbCL v1.0",
        sha256=(
            "494617797a4398f3051f302e9f690df8fb4b349b48958c4d417eda15414fd88b"
        ),
        size=555_578,
    ),
    "houses": _task(
        task_id=363678,
        data_id=46934,
        target="LnMedianHouseValue",
        n_rows=20_640,
        n_features=8,
        description="Log median house values of California block groups",
        license="Public",
        sha256=(
            "94cd663542680058406a14b6485788844f2782ef19614aa734efdad98e172e04"
        ),
        size=9_367_635,
    ),
    "miami_housing": _task(
        task_id=363686,
        data_id=46942,
        target="SALE_PRC",
        n_rows=13_776,
        n_features=15,
        description="Sale prices of single-family homes in Miami, 2016",
        license="CC BY-NC-SA",
        sha256=(
            "ff6cf25f064b9c28fdfca54243668af27463a0f4599bf706312a3c341f7fd7d1"
        ),
        size=6_141_562,
        parser="liac-arff",
    ),
    "physiochemical_protein": _task(
        task_id=363693,
        data_id=46949,
        target="ResidualSize",
        n_rows=45_730,
        n_features=9,
        description="Deviation of protein tertiary structures, from CASP 5-9",
        license="CC BY 4.0",
        sha256=(
            "8a404621daffccdca9198dbc2b6bdedb081b175f42d1d0a6c9448d58c7487ac8"
        ),
        size=21_159_951,
    ),
    "qsar_tid_11": _task(
        task_id=363697,
        data_id=46953,
        target="MEDIAN_PXC50",
        n_rows=5_742,
        n_features=1_024,
        description="Bioactivity of molecules against one target, from ChEMBL",
        license="Public",
        sha256=(
            "a9c2076eea9f13339491dcff3f4587b4907ff67fcb2af089d8801aaa14404057"
        ),
        size=2_493_320,
    ),
    "qsar_fish_toxicity": _task(
        task_id=363698,
        data_id=46954,
        target="LC50",
        n_rows=907,
        n_features=6,
        description="Acute toxicity of chemicals to fathead minnows",
        license="CC BY 4.0",
        sha256=(
            "19be9685c74a063bd93423cf5dd5f5ef8243bb1965de6c6c56694dbaa9f4a0ed"
        ),
        size=368_717,
    ),
    "superconductivity": _task(
        task_id=363705,
        data_id=46961,
        target="critical_temp",
        n_rows=21_263,
        n_features=81,
        description="Critical temperatures of superconductors",
        license="CC BY 4.0",
        sha256=(
            "6999c31011f7044479c4aae7c386f1ea42cd08936a85ca217aaae53a03ab8491"
        ),
        size=9_660_456,
    ),
    "wine_quality": _task(
        task_id=363708,
        data_id=46964,
        target="median_wine_quality",
        n_rows=6_497,
        n_features=12,
        description="Quality scores of red and white Portuguese wines",
        license="CC BY 4.0",
        sha256=(
            "a8d15a50fd2a7cfaf13bbe54ee2f91211a3a1406d9afb4e6642df68243250c15"
        ),
        size=2_825_521,
    ),
    "amazon_employee_access": _task(
        task_id=363613,
        data_id=46905,
        target="ResourceApproved",
        n_rows=32_769,
        n_features=9,
        description="Employee resource access approvals at Amazon",
        license="Public Domain",
        sha256=(
            "fd1a8de6385321a6a6325ccee7a78f09c8cf42ea2797936d88231d44cc8d617b"
        ),
        size=15_068_281,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "anneal": _task(
        task_id=363614,
        data_id=46906,
        target="classes",
        n_rows=898,
        n_features=38,
        description="Steel annealing surface defects and grades, from UCI",
        license="CC BY 4.0",
        sha256=(
            "5176410a6e19eb68d7901d31bb05b4111308f103f0d1b4dad592e49f290a4de3"
        ),
        size=365_015,
        parser="liac-arff",
        task="classification",
        n_classes=5,
    ),
    "aps_failure": _task(
        task_id=363616,
        data_id=46908,
        target="AirPressureSystemFailure",
        n_rows=76_000,
        n_features=170,
        description="Air pressure system failures in Scania trucks",
        license="CC BY 4.0",
        sha256=(
            "248095ec9fcada1021859ee0fbf1974b78fbb3dcc32622b50148462b2c7daa15"
        ),
        size=35_386_839,
        task="classification",
        n_classes=2,
    ),
    "bank_marketing": _task(
        task_id=363618,
        data_id=46910,
        target="SubscribeTermDeposit",
        n_rows=45_211,
        n_features=13,
        description="Term deposit subscriptions from a bank marketing campaign",
        license="CC BY 4.0",
        sha256=(
            "23f3bdbfac922624f67253f14396abddf65cac6c3df6462551628544d19a1141"
        ),
        size=20_916_013,
        task="classification",
        n_classes=2,
    ),
    "bank_customer_churn": _task(
        task_id=363619,
        data_id=46911,
        target="churn",
        n_rows=10_000,
        n_features=10,
        description="Bank customer churn indicators",
        license="Public",
        sha256=(
            "8d3ac56798489457412ba8c475982221aafbe33868b2dc4c2e19266ca7a04e17"
        ),
        size=4_366_848,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "bioresponse": _task(
        task_id=363620,
        data_id=46912,
        target="MoleculeElicitsResponse",
        n_rows=3_751,
        n_features=1_776,
        description=(
            "Biological responses of molecules from chemical descriptors"
        ),
        license="Public Domain",
        sha256=(
            "764bc21cc554ce73eb645d44c20f3fa61c7ff993f7eeba8c2b5ceee267bf1b59"
        ),
        size=1_617_280,
        task="classification",
        n_classes=2,
    ),
    "blood_transfusion_service_center": _task(
        task_id=363621,
        data_id=46913,
        target="DonatedBloodInMarch2007",
        n_rows=748,
        n_features=4,
        description=(
            "Blood donor repeat visits at a transfusion center in Taiwan"
        ),
        license="CC BY 4.0",
        sha256=(
            "ecef9dc7052aadb1152f5955d2750754f81bebd7b34085769d4efd71232ba876"
        ),
        size=303_541,
        task="classification",
        n_classes=2,
    ),
    "churn": _task(
        task_id=363623,
        data_id=46915,
        target="CustomerChurned",
        n_rows=5_000,
        n_features=19,
        description="Telecom customer churn indicators",
        license="MIT",
        sha256=(
            "f25454e6da408c210b001b2d6d81d24757817ec505f0d1caf8553618dd864803"
        ),
        size=2_166_834,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "coil2000_insurance_policies": _task(
        task_id=363624,
        data_id=46916,
        target="MobileHomePolicy",
        n_rows=9_822,
        n_features=85,
        description="Caravan insurance policy ownership, from CoIL 2000",
        license="CC BY 4.0",
        sha256=(
            "2049b946c8bf721f13648788585a90a0e5d8ced04377c32a053e75c1145fd6fc"
        ),
        size=4_288_536,
        task="classification",
        n_classes=2,
    ),
    "credit_g": _task(
        task_id=363626,
        data_id=46918,
        target="good_or_bad_customer",
        n_rows=1_000,
        n_features=20,
        description="German credit risk records, from Statlog",
        license="CC BY 4.0",
        sha256=(
            "8eaeca1e8b783d94604a04a2ce4af14c4d643ca6d88249741cbe87cee4a541eb"
        ),
        size=406_837,
        task="classification",
        n_classes=2,
    ),
    "credit_card_clients_default": _task(
        task_id=363627,
        data_id=46919,
        target="DefaultOnPaymentNextMonth",
        n_rows=30_000,
        n_features=23,
        description="Credit card payment defaults in Taiwan",
        license="CC BY 4.0",
        sha256=(
            "b7c08e2d431bd2a702a45dce759ccb77b73f41a43fc9eb57bb9b22a1aaca8074"
        ),
        size=13_766_856,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "customer_satisfaction_in_airline": _task(
        task_id=363628,
        data_id=46920,
        target="satisfaction",
        n_rows=129_880,
        n_features=21,
        description="Airline passenger satisfaction survey responses",
        license="CC0",
        sha256=(
            "6c381da831abe3ce79ba85378fe0c6f729ea7713077e71041780036238c095c8"
        ),
        size=61_606_861,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "diabetes": _task(
        task_id=363629,
        data_id=46921,
        target="TestedPositiveForDiabetes",
        n_rows=768,
        n_features=8,
        description="Diabetes diagnoses among female patients",
        license="CC0",
        sha256=(
            "c5446058e91c2d415cee57ad9b162902aeffcb160eb5656c2ab44494c721c458"
        ),
        size=311_717,
        task="classification",
        n_classes=2,
    ),
    "diabetes130us": _task(
        task_id=363630,
        data_id=46922,
        target="EarlyReadmission",
        n_rows=71_518,
        n_features=47,
        description="Hospital readmissions of US diabetes patients",
        license="CC BY 4.0",
        sha256=(
            "bb183d3c72c52de7c428b9e5ce72057659dfcabda7e3bef51a3fdb98917d432d"
        ),
        size=33_280_302,
        task="classification",
        n_classes=2,
    ),
    "ecommerce_shipping_data": _task(
        task_id=363632,
        data_id=46924,
        target="ArrivedLate",
        n_rows=10_999,
        n_features=10,
        description="On-time delivery of e-commerce shipments",
        license="Public Domain",
        sha256=(
            "e009d41940b7393745e47ad67a7ce6c75b4c6858ea1d0b66ee8532ac2713ceb5"
        ),
        size=4_836_380,
        task="classification",
        n_classes=2,
    ),
    "fitness_club": _task(
        task_id=363671,
        data_id=46927,
        target="attended",
        n_rows=1_500,
        n_features=6,
        description="Fitness club class attendance records",
        license="Public Domain",
        sha256=(
            "1cc81a0ec8b78e739cc600e915bb30fd5229779e56789c4e03c0a04e805950e6"
        ),
        size=626_841,
        task="classification",
        n_classes=2,
    ),
    "give_me_some_credit": _task(
        task_id=363673,
        data_id=46929,
        target="FinancialDistressNextTwoYears",
        n_rows=150_000,
        n_features=10,
        description="Two-year consumer credit delinquency outcomes",
        license="Public",
        sha256=(
            "baf88a57ad38ee1be65f269e131131fc0554094b91b224bbe2d79ed04961b371"
        ),
        size=71_666_845,
        task="classification",
        n_classes=2,
    ),
    "hazelnut_spread_contaminant_detection": _task(
        task_id=363674,
        data_id=46930,
        target="Contaminated",
        n_rows=2_400,
        n_features=30,
        description="Contaminant detection in hazelnut spread samples",
        license="CC BY-SA",
        sha256=(
            "ada6a5b96eb8ba57039500a4ee68478527bec7b5609140f503936d58038346cb"
        ),
        size=1_022_866,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "heloc": _task(
        task_id=363676,
        data_id=46932,
        target="RiskPerformance",
        n_rows=10_459,
        n_features=23,
        description="Home equity line of credit risk performance",
        license="Public",
        sha256=(
            "dfd1379141cb2ae455308031790883096c36a616437e469ac2681f0399c7a19b"
        ),
        size=4_582_564,
        task="classification",
        n_classes=2,
    ),
    "hiva_agnostic": _task(
        task_id=363677,
        data_id=46933,
        target="CompoundActivity",
        n_rows=3_845,
        n_features=1_617,
        description=(
            "Compound activity against HIV in an agnostic screening set"
        ),
        license="Public",
        sha256=(
            "3e00b9e902258493147745e265d17069a37784d9471c99bd17890428033cab8a"
        ),
        size=1_658_642,
        parser="liac-arff",
        task="classification",
        n_classes=3,
    ),
    "hr_analytics_job_change_of_data_scientists": _task(
        task_id=363679,
        data_id=46935,
        target="LookingForJobChange",
        n_rows=19_158,
        n_features=12,
        description="Job-change intent of data science candidates",
        license="CC0",
        sha256=(
            "12dfd11fc403ad90f6313bcb983260c6741dc552ab7e8b2d9855886553a60bb4"
        ),
        size=8_671_131,
        task="classification",
        n_classes=2,
    ),
    "in_vehicle_coupon_recommendation": _task(
        task_id=363681,
        data_id=46937,
        target="AcceptCoupon",
        n_rows=12_684,
        n_features=24,
        description="Acceptance of in-vehicle coupon recommendations",
        license="CC BY 4.0",
        sha256=(
            "a9c6a3170aaabae73b91ca31f2b38f3dc7ae9da2de9c6e2074c6eee8de2ae19e"
        ),
        size=5_628_341,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "is_this_a_good_customer": _task(
        task_id=363682,
        data_id=46938,
        target="bad_client_target",
        n_rows=1_723,
        n_features=13,
        description="Consumer loan repayment risk records",
        license="CC0",
        sha256=(
            "602b06ab19ba2aa186d914b39573f3440f2ae477c87f72aadfe4d8b1c79a3aa8"
        ),
        size=724_972,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "kddcup09_appetency": _task(
        task_id=363683,
        data_id=46939,
        target="appetency",
        n_rows=50_000,
        n_features=212,
        description="Telecom customer product appetency, from KDD Cup 2009",
        license="Public",
        sha256=(
            "c660aa971c3b42ec820eb976f0be4c356f51f1823b0439d9c199e7853ba823ba"
        ),
        size=23_166_847,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "marketing_campaign": _task(
        task_id=363684,
        data_id=46940,
        target="Response",
        n_rows=2_240,
        n_features=25,
        description="Customer responses to marketing campaign offers",
        license="Public",
        sha256=(
            "aab7701ec1345ed03a81e58acb9519150088b75f295f7560d27fa42b97ac1c21"
        ),
        size=952_447,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "maternal_health_risk": _task(
        task_id=363685,
        data_id=46941,
        target="RiskLevel",
        n_rows=1_014,
        n_features=6,
        description="Maternal health risk levels from clinical vitals",
        license="CC BY 4.0",
        sha256=(
            "40cb502bf5c780c9a851c304dd75cdeac689aa1532a3820f44f44de442c3ad4c"
        ),
        size=413_009,
        task="classification",
        n_classes=3,
    ),
    "naticusdroid": _task(
        task_id=363689,
        data_id=46969,
        target="Malware",
        n_rows=7_491,
        n_features=86,
        description="Android malware classification from app permissions",
        license="CC BY 4.0",
        sha256=(
            "fa15df1db0e0593a85994e881e189afcb3e990ecd72445c28bb722babb12e6d2"
        ),
        size=3_262_881,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "online_shoppers_intention": _task(
        task_id=363691,
        data_id=46947,
        target="Revenue",
        n_rows=12_330,
        n_features=17,
        description="Purchasing intent of online shopping sessions",
        license="CC BY 4.0",
        sha256=(
            "cf202c1ffa252c774e9a391b6babded7afd5a7060edb7c2cb090b3f9c021cdef"
        ),
        size=5_461_954,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "polish_companies_bankruptcy": _task(
        task_id=363694,
        data_id=46950,
        target="company_bankrupt",
        n_rows=5_910,
        n_features=64,
        description="Bankruptcy outcomes of Polish companies",
        license="CC BY 4.0",
        sha256=(
            "b7a25dd575855d96d4359c8db09a339b6f675b2fd7cdc4dd4fd4bb79e5c34890"
        ),
        size=2_567_256,
        task="classification",
        n_classes=2,
    ),
    "qsar_biodeg": _task(
        task_id=363696,
        data_id=46952,
        target="Biodegradable",
        n_rows=1_054,
        n_features=41,
        description=(
            "Ready biodegradability of chemicals from molecular descriptors"
        ),
        license="CC BY 4.0",
        sha256=(
            "e2ad9b59b06c92efafc5a9e3e89a358fc7737dece24db295595c75962f3154d2"
        ),
        size=430_600,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
    "sdss17": _task(
        task_id=363699,
        data_id=46955,
        target="ObjectType",
        n_rows=78_053,
        n_features=11,
        description="Sloan Digital Sky Survey DR17 object classes",
        license="Public Domain",
        sha256=(
            "32ebe9de2fa0b2b2a1cc5e506e7ff1197c80fc731584adbd1b9288c56e185de3"
        ),
        size=36_351_745,
        parser="liac-arff",
        task="classification",
        n_classes=3,
    ),
    "seismic_bumps": _task(
        task_id=363700,
        data_id=46956,
        target="HighEnergySeismicBump",
        n_rows=2_584,
        n_features=15,
        description="High-energy seismic bump hazards in coal mines",
        license="CC BY 4.0",
        sha256=(
            "ad73cb9e0154acd1dec4746e44fc0c1789f50caec50497eeffe664f7d9020f2f"
        ),
        size=1_103_802,
        task="classification",
        n_classes=2,
    ),
    "splice": _task(
        task_id=363702,
        data_id=46958,
        target="SiteType",
        n_rows=3_190,
        n_features=60,
        description="Splice-junction boundaries in primate DNA sequences",
        license="CC BY 4.0",
        sha256=(
            "cf23baee5b4ca83b8e56459b4a5547f69ce10645ef65e6b07c53f938ec7a00c0"
        ),
        size=1_370_435,
        task="classification",
        n_classes=3,
    ),
    "students_dropout_and_academic_success": _task(
        task_id=363704,
        data_id=46960,
        target="AcademicOutcome",
        n_rows=4_424,
        n_features=36,
        description=(
            "Higher-education student dropout and graduation outcomes"
        ),
        license="CC BY 4.0",
        sha256=(
            "a5008b6d840b309c82cb7a8c5f246bd04567afad492f15594868055132dd44fe"
        ),
        size=1_913_426,
        task="classification",
        n_classes=3,
    ),
    "taiwanese_bankruptcy_prediction": _task(
        task_id=363706,
        data_id=46962,
        target="Bankrupt",
        n_rows=6_819,
        n_features=94,
        description="Bankruptcy outcomes of Taiwanese companies",
        license="CC BY 4.0",
        sha256=(
            "804e833ff8344336975f98066e95694de58891f91a84bea69ca6d1ebd08d6537"
        ),
        size=2_967_220,
        task="classification",
        n_classes=2,
    ),
    "website_phishing": _task(
        task_id=363707,
        data_id=46963,
        target="WebsiteType",
        n_rows=1_353,
        n_features=9,
        description=(
            "Phishing classification of websites from URL and page features"
        ),
        license="CC BY 4.0",
        sha256=(
            "aef0c87787ad12fd6673925f56747396b8177c274850e5603b4c65071c44ee12"
        ),
        size=562_165,
        task="classification",
        n_classes=3,
    ),
    "mic": _task(
        task_id=363711,
        data_id=46980,
        target="LET_IS",
        n_rows=1_699,
        n_features=111,
        description=(
            "Lethal outcomes after myocardial infarction, from clinical records"
        ),
        license="CC BY 4.0",
        sha256=(
            "534c74f4da6e639f4c623dc9c3c6989279e00bf6b9aa74f0dfb2a18f793f58ce"
        ),
        size=714_392,
        parser="liac-arff",
        task="classification",
        n_classes=8,
    ),
    "jm1": _task(
        task_id=363712,
        data_id=46979,
        target="defects",
        n_rows=10_885,
        n_features=21,
        description="Software module defects in NASA metrics data (JM1)",
        license="Public Domain",
        sha256=(
            "db3ea5ac729726780ffe2b2c7adf7ae6d1fce5d45a51fd47ff227761a05418a0"
        ),
        size=4_782_782,
        parser="liac-arff",
        task="classification",
        n_classes=2,
    ),
}
"""TabArena's 51 tasks (13 regression and 38 classification), by lazy's name."""
