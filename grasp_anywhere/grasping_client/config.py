from dataclasses import dataclass
from enum import Enum


class GraspingMode(Enum):
    DEPTH_SEGMENTATION = "depth_segmentation"
    POINTCLOUD_SEGMENTATION = "pointcloud_segmentation"
    POINTCLOUD_ZOOM_SEGMENTATION = "pointcloud_zoom_segmentation"


@dataclass
class GraspingConfig:
    mode: GraspingMode = GraspingMode.DEPTH_SEGMENTATION
    url: str = "http://localhost:4003"
    timeout: float = 30
    zoom_radius: float = 0.5
    target_zoom_dist: float = 0.4
    score_threshold: float = 0.4
    depth_image_scaling: float = 1000.0  # Convert meters to mm for uint16 PNG.
    uses_contactdiffusion: bool = False

    @classmethod
    def from_services(cls, services):
        contactdiffusion_url = services.get("contactdiffusion_url")
        if contactdiffusion_url:
            return cls(
                url=contactdiffusion_url,
                timeout=services.get("grasp_timeout", 120),
                uses_contactdiffusion=True,
            )
        return cls(
            url=services.get("graspnet_url", "http://localhost:4003"),
            timeout=services.get("grasp_timeout", 30),
        )
