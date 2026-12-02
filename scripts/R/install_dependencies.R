cran_packages <- c(
    "data.table",
    "ggplot2",
    "pheatmap"
)

bioc_packages <- c(
    "DESeq2",
    "edgeR",
    "limma",
    "GenomicRanges",
    "IRanges",
    "S4Vectors",
    "GenomeInfoDb",
    "rtracklayer",
    "clusterProfiler",
    "org.Hs.eg.db",
    "AnnotationDbi",
    "ReactomePA"
)

if (!requireNamespace("BiocManager", quietly = TRUE)) {
    install.packages(
        "BiocManager",
        repos = "https://cloud.r-project.org"
    )
}

for (pkg in cran_packages) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
        install.packages(
            pkg,
            repos = "https://cloud.r-project.org"
        )
    }
}

for (pkg in bioc_packages) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
        BiocManager::install(
            pkg,
            ask = FALSE,
            update = FALSE
        )
    }
}

message("R dependency installation completed.")
