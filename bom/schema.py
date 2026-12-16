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
    qty: int = Field(..., ge=0, description="Number of pieces.")
    unit: str = Field(..., description="Unit of quantity (pcs / m2 / set / kg).")
    stock_length_mm: Optional[float] = Field(default=None, description="Stock length used for ordering [mm].")
    order_qty: Optional[int] = Field(default=None, description="Number of stock pieces to order.")
    cut_service: str = Field(default="", description="Cut service type / supplier note.")
    processing: str = Field(default="", description="Shop processing note.")
    notes: str = Field(default="", description="Design / derivation note.")
    stock_key: str = Field(default="", description="Internal key for cut-list grouping.")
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
    status: str = Field(default="TBD", description="Confirmation status note.")
    stock_length_mm: Optional[float] = Field(default=None, description="Available stock length [mm].")
    cut_service: Optional[str] = Field(default=None, description="Name of cut service / supplier.")
    kerf_mm: Optional[float] = Field(default=None, description="Saw kerf per cut [mm].")
    min_cut_length_mm: Optional[float] = Field(default=None, description="Minimum processable cut length [mm].")
    tolerance_mm: Optional[float] = Field(default=None, description="Cutting tolerance [mm].")


class SupplementPart(BaseModel):
    """Supplementary part definition loaded from bom/supplement.yaml."""

    part_id: str = Field(..., description="Unique part identifier.")
    category: str = Field(..., description="Material / part category.")
    name: str = Field(..., description="Display name.")
    spec: str = Field(..., description="Specification.")
    cut_length_mm: Optional[float] = Field(default=None, description="Cut length per piece [mm].")
    qty: int = Field(..., ge=0, description="Number of pieces.")
    unit: str = Field(..., description="Unit of quantity.")
    stock_key: str = Field(default="", description="Key into shop_conditions used for cut-list packing.")
    processing: str = Field(default="", description="Shop processing note.")
    notes: str = Field(default="", description="Design / derivation note.")


class SupplementFile(BaseModel):
    """Top-level schema for bom/supplement.yaml."""

    shop_conditions: dict[str, ShopCondition] = Field(default_factory=dict)
    parts: list[SupplementPart] = Field(default_factory=list)
