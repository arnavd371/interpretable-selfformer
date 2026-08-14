from __future__ import annotations

import csv


MOUSE_BRAIN_MARKERS = {
    'cortex_upper': [
        'Lamp5', 'Cux1', 'Cux2', 'Rorb',
        'Satb2', 'Rasgrf2', 'Chrm2', 'Pou3f1',
        'Nr2f2', 'Emx1'
    ],
    'cortex_deep': [
        'Pcp4', 'Fezf2', 'Bcl11b', 'Foxp2',
        'Tbr1', 'Ctgf', 'Sulf2', 'Nxph4',
        'Rprm', 'Lhx2'
    ],
    'cortex_all': [
        'Lamp5', 'Cux1', 'Cux2', 'Rorb',
        'Satb2', 'Pcp4', 'Fezf2', 'Bcl11b',
        'Foxp2', 'Tbr1', 'Nr2f2', 'Emx1',
        'Rasgrf2', 'Lhx2', 'Foxp1', 'Pou3f1'
    ],
    'hippocampus': [
        'Prox1', 'Nts', 'C1ql2', 'Kcnip1',
        'Hpca', 'Fibcd1', 'Wfs1', 'Crym',
        'Dsp', 'Lct'
    ],
    'striatum': [
        'Gpr88', 'Drd1', 'Drd2', 'Pde10a',
        'Penk', 'Tac1', 'Ppp1r1b', 'Rarb',
        'Arpp21', 'Rgs9', 'Tmem130'
    ],
    'hypothalamus': [
        'Pmch', 'Cartpt', 'Hcrt', 'Npy',
        'Agrp', 'Pomc', 'Sst', 'Trh',
        'Avp', 'Oxt'
    ],
    'thalamus': [
        'Pvalb', 'Sst', 'Gad1', 'Adora1',
        'Nrxn1', 'Calb2', 'Kcnab1'
    ],
    'cerebellum': [
        'Pcp2', 'Calb1', 'Syt2', 'Itpr1',
        'Grid2', 'Aldoc', 'Car8'
    ],
    'white_matter': [
        'Mbp', 'Plp1', 'Mog', 'Cnp',
        'Mag', 'Fa2h', 'Gjb1', 'Ermn'
    ]
}

# Build the comprehensive 'all' list as a deduplicated union of all regions
ALL_MARKERS = list(dict.fromkeys([marker for region in MOUSE_BRAIN_MARKERS.values() for marker in region]))


class SpatialMarkerDatabase:
    MOUSE_BRAIN_VISIUM_MARKERS = MOUSE_BRAIN_MARKERS

    def get_markers(self, tissue: str, region: str) -> list[str]:
        # "mouse_brain" maps to the whole MOUSE_BRAIN_MARKERS dict;
        # a more specific tissue key (e.g. "cortex") maps to its sub-dict.
        if tissue == "mouse_brain":
            region_data = self.MOUSE_BRAIN_VISIUM_MARKERS.get(region, [])
        else:
            region_data = self.MOUSE_BRAIN_VISIUM_MARKERS.get(tissue, {})
        if isinstance(region_data, dict):
            return region_data.get(region, region_data.get("all", []))
        return region_data if isinstance(region_data, list) else []

    def get_all_markers(self, tissue: str) -> list[str]:
        # Support "mouse_brain" to return all markers across all regions
        if tissue == "mouse_brain":
            all_markers: set[str] = set()
            for region_data in self.MOUSE_BRAIN_VISIUM_MARKERS.values():
                if isinstance(region_data, list):
                    all_markers.update(region_data)
                elif isinstance(region_data, dict):
                    for v in region_data.values():
                        if isinstance(v, list):
                            all_markers.update(v)
            return list(all_markers)
        tissue_data = self.MOUSE_BRAIN_VISIUM_MARKERS.get(tissue, [])
        if isinstance(tissue_data, dict):
            all_markers = set()
            for v in tissue_data.values():
                if isinstance(v, list):
                    all_markers.update(v)
            return list(all_markers)
        elif isinstance(tissue_data, list):
            return tissue_data
        return []

    def is_known_marker(self, gene: str, tissue: str) -> bool:
        return gene in self.get_all_markers(tissue)

    def get_region_for_gene(self, gene: str, tissue: str) -> str:
        tissue_data = self.MOUSE_BRAIN_VISIUM_MARKERS.get(tissue, {})
        if isinstance(tissue_data, dict):
            for region, genes in tissue_data.items():
                if isinstance(genes, list) and gene in genes:
                    return region
        return "unknown"

    def load_custom(self, path: str) -> dict:
        custom = {}
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                region = row.get("region", "custom")
                gene = row.get("gene", "")
                if region not in custom:
                    custom[region] = []
                if gene:
                    custom[region].append(gene)
        return custom