"""Pydantic schemas for the BOM / cut-list generator."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class BomItem(BaseModel):
    """One row of the bill of materials."""

    part_id: str = Field(..., description="Unique part identifier.")
    category: str = Field(..., description="Material / part category.")
    name: str = Field(..., description="Display name of the part.")
    spec: str = Field(..., description="Specification / material grade.")
    cut_length_mm: Optional[float] = Field(default=None, description="Required cut length per piece [mm].")
    qty: Optional[float] = Field(
        default=None, ge=0, description="Number of pieces or area; None when pending confirmation."
    )
    unit: str = Field(..., description="Unit of quantity (pcs / m2 / set / kg).")
    stock_length_mm: Optional[float] = Field(default=None, description="Stock length used for ordering [mm].")
    order_qty: Optional[int] = Field(default=None, description="Number of stock pieces to order.")
    cut_service: str = Field(default="", description="Cut service type / supplier note.")
    processing: str = Field(default="", description="Shop processing note.")
    notes: str = Field(default="", description="Design / derivation note.")
    stock_key: str = Field(default="", description="Internal key for cut-list grouping.")
    source: str = Field(default="", description="Source key in params or supplement.")
    cae_element_id: str = Field(default="", description="Corresponding CAE element IDs, if any.")
    quantity_basis: str = Field(default="", description="How the quantity is derived.")
    vendor: str = Field(default="", description="Estimate: vendor name.")
    sku: str = Field(default="", description="Estimate: SKU / catalog number.")
    url: str = Field(default="", description="Estimate: product URL.")
    unit_price_ex_tax: Optional[int] = Field(default=None, description="Estimate: unit price before tax [JPY].")
    cut_fee_ex_tax: Optional[int] = Field(default=None, description="Estimate: cut fee before tax [JPY].")


class CutListItem(BaseModel):
    """One row of the shop cut list."""

    stock_no: int = Field(..., ge=1, description="Sequential stock piece number.")
    category: str = Field(..., description="Material category.")
    spec: str = Field(..., description="Material specification.")
    stock_length_mm: Optional[float] = Field(default=None, description="Stock length [mm].")
    cuts_detail: str = Field(..., description="Aggregated description of cuts from this stock.")
    kerf_loss_mm: float = Field(default=0.0, description="Total kerf loss in this stock [mm].")
    remnant_mm: float = Field(default=0.0, description="Waste remnant after cutting [mm].")
    cut_service: str = Field(default="", description="Cut service note.")
    notes: str = Field(default="", description="Pending / tolerance note.")


class ShopCondition(BaseModel):
    """Unconfirmed shop condition for a material / process."""

    spec: str = Field(..., description="Material specification.")
    display_name: str = Field(default="", description="Japanese display name for the material group.")
    status: str = Field(default="TBD", description="Confirmation status note.")
    stock_length_mm: Optional[float] = Field(default=None, description="Available stock length [mm].")
    cut_service: Optional[str] = Field(default=None, description="Name of cut service / supplier.")
    kerf_mm: Optional[float] = Field(default=None, description="Saw kerf per cut [mm].")
    kerf_count_rule: str = Field(default="n_minus_1", description="How kerf loss is counted: 'n_minus_1' or 'n'.")
    end_trim_mm: Optional[float] = Field(default=None, description="End trim / facing loss per stock piece [mm].")
    min_cut_length_mm: Optional[float] = Field(default=None, description="Minimum processable cut length [mm].")
    tolerance_mm: Optional[float] = Field(default=None, description="Cutting tolerance [mm].")


class SupplementPart(BaseModel):
    """Supplementary part definition loaded from bom/supplement.yaml."""

    part_id: str = Field(..., description="Unique part identifier.")
    category: str = Field(..., description="Material / part category.")
    name: str = Field(..., description="Display name.")
    spec: str = Field(..., description="Specification.")
    cut_length_mm: Optional[float] = Field(default=None, description="Cut length per piece [mm].")
    qty: Optional[int] = Field(default=None, ge=0, description="Number of pieces; None when derived by generator.")
    unit: str = Field(..., description="Unit of quantity.")
    stock_key: str = Field(default="", description="Key into shop_conditions used for cut-list packing.")
    processing: str = Field(default="", description="Shop processing note.")
    notes: str = Field(default="", description="Design / derivation note.")


class P1P2CutLengthAssumption(BaseModel):
    """Assumption note for P1/P2 cut length correction."""

    description: str = ""
    note: str = ""
    correction_mm: Optional[float] = None


class CutListAssumption(BaseModel):
    """Assumption note for cut-list calculation."""

    description: str = ""
    kerf_count_rule: str = "n_minus_1"
    kerf_count_note: str = ""
    end_trim_mm: Optional[float] = None
    end_trim_note: str = ""


class FastenerPitchAssumption(BaseModel):
    """Assumption for fastener spacing / count (expert-specified, may be null)."""

    pitch_m2_per_screw: Optional[float] = Field(
        default=None, gt=0, description="Roof area covered by one screw [m2/screw]."
    )
    note: str = ""


class P7BraceAssumption(BaseModel):
    """Assumption for P7 diagonal brace attachment point and length derivation."""

    description: str = ""
    attached_bay: Optional[str] = Field(default=None, description="Bay the brace attaches to (front / rear / both).")
    height_start_mm: Optional[float] = Field(default=None, ge=0, description="Brace lower end height [mm].")
    height_end_mm: Optional[float] = Field(default=None, ge=0, description="Brace upper end height [mm].")
    note: str = ""


class Assumptions(BaseModel):
    """Design assumptions tracked in the supplement file."""

    p1_p2_cut_length: P1P2CutLengthAssumption = Field(
        default_factory=P1P2CutLengthAssumption
    )
    cut_list: CutListAssumption = Field(default_factory=CutListAssumption)
    fastener_pitch: FastenerPitchAssumption = Field(default_factory=FastenerPitchAssumption)
    p7_brace: P7BraceAssumption = Field(default_factory=P7BraceAssumption)


class SupplementFile(BaseModel):
    """Top-level schema for bom/supplement.yaml."""

    shop_conditions: dict[str, ShopCondition] = Field(default_factory=dict)
    parts: list[SupplementPart] = Field(default_factory=list)
    assumptions: Assumptions = Field(default_factory=Assumptions)
    fastener_margin_ratio: float = Field(default=1.0, gt=0)
