suppressPackageStartupMessages({
    library(DESeq2)
    library(ggplot2)
    library(pheatmap)
})

dir.create("figures/rnaseq", recursive = TRUE,
           showWarnings = FALSE)

dir.create("results/qc/rnaseq", recursive = TRUE,
           showWarnings = FALSE)

dir.create("data/processed/rnaseq", recursive = TRUE,
           showWarnings = FALSE)

counts <- as.matrix(read.delim(
    "data/processed/rnaseq/gene_count_matrix.tsv",
    row.names = 1,
    check.names = FALSE
))

metadata <- read.delim(
    "data/processed/rnaseq/sample_metadata.tsv",
    row.names = 1
)

stopifnot(
    identical(colnames(counts), rownames(metadata)),
    all(counts >= 0),
    all(counts == round(counts))
)

metadata$condition <- factor(metadata$condition)
metadata$cell_line <- factor(metadata$cell_line)
metadata$group <- factor(metadata$group)

cat("\n========================================\n")
cat("RNA-SEQ NORMALISATION AND QC\n")
cat("========================================\n")

cat("Original genes:", nrow(counts), "\n")
cat("Total samples:", ncol(counts), "\n")

# Retain genes with at least 10 counts
# in at least two samples.

keep <- rowSums(counts >= 10) >= 2

filtered <- counts[keep, , drop = FALSE]

cat("Retained genes:", nrow(filtered), "\n")
cat("Removed genes:", sum(!keep), "\n")
cat("Retained percentage:",
    round(mean(keep) * 100, 2), "%\n")

# Combined dataset for exploratory QC only

dds <- DESeqDataSetFromMatrix(
    countData = filtered,
    colData = metadata,
    design = ~ group
)

dds <- estimateSizeFactors(dds)

vsd <- varianceStabilizingTransformation(
    dds,
    blind = TRUE
)

normalised <- counts(dds, normalized = TRUE)
vst_matrix <- assay(vsd)

write.table(
    normalised,
    "data/processed/rnaseq/normalised_counts.tsv",
    sep = "\t",
    quote = FALSE,
    col.names = NA
)

write.table(
    vst_matrix,
    "data/processed/rnaseq/vst_matrix.tsv",
    sep = "\t",
    quote = FALSE,
    col.names = NA
)

saveRDS(
    vsd,
    "data/processed/rnaseq/vst_object.rds"
)

# Size factors

sf <- data.frame(
    sample_id = colnames(dds),
    cell_line = metadata$cell_line,
    condition = metadata$condition,
    size_factor = sizeFactors(dds)
)

write.csv(
    sf,
    "results/qc/rnaseq/size_factors.csv",
    row.names = FALSE
)

cat("\nDESEQ2 SIZE FACTORS\n")
print(sf, row.names = FALSE)

p_sf <- ggplot(
    sf,
    aes(x = sample_id, y = size_factor,
        fill = cell_line)
) +
    geom_col() +
    geom_hline(
        yintercept = 1,
        linetype = "dashed"
    ) +
    theme_bw(base_size = 12) +
    theme(
        axis.text.x = element_text(
            angle = 45, hjust = 1
        )
    ) +
    labs(
        title = "DESeq2 size factors",
        x = "Sample",
        y = "Size factor",
        fill = "Cell line"
    )

ggsave(
    "figures/rnaseq/01_size_factors.png",
    p_sf,
    width = 9,
    height = 5,
    dpi = 300
)

# Principal component analysis

pca_data <- plotPCA(
    vsd,
    intgroup = c("cell_line", "condition"),
    ntop = 500,
    returnData = TRUE
)

percent_var <- round(
    100 * attr(pca_data, "percentVar"), 2
)

cat("\nPCA VARIANCE EXPLAINED\n")
cat("PC1:", percent_var[1], "%\n")
cat("PC2:", percent_var[2], "%\n")

write.csv(
    pca_data,
    "results/qc/rnaseq/pca_coordinates.csv",
    row.names = FALSE
)

p_pca <- ggplot(
    pca_data,
    aes(
        PC1, PC2,
        colour = cell_line,
        shape = condition
    )
) +
    geom_point(size = 4) +
    geom_text(
        aes(label = name),
        vjust = -1,
        size = 2.8,
        show.legend = FALSE
    ) +
    theme_bw(base_size = 12) +
    labs(
        title = "RNA-seq principal component analysis",
        subtitle = "Top 500 most variable genes",
        x = paste0("PC1: ", percent_var[1], "%"),
        y = paste0("PC2: ", percent_var[2], "%"),
        colour = "Cell line",
        shape = "Condition"
    )

ggsave(
    "figures/rnaseq/02_pca_all_samples.png",
    p_pca,
    width = 10,
    height = 7,
    dpi = 300
)

# Sample correlation

cor_matrix <- cor(
    vst_matrix,
    method = "pearson"
)

annotation <- metadata[, c(
    "cell_line", "condition"
), drop = FALSE]

write.csv(
    cor_matrix,
    "results/qc/rnaseq/sample_correlations.csv"
)

pheatmap(
    cor_matrix,
    annotation_col = annotation,
    annotation_row = annotation,
    display_numbers = TRUE,
    number_format = "%.2f",
    fontsize_number = 8,
    main = "Sample correlation: VST expression",
    filename = "figures/rnaseq/03_sample_correlation.png",
    width = 10,
    height = 9
)

# Within-condition replicate consistency

replicate_qc <- do.call(
    rbind,
    lapply(
        unique(as.character(metadata$group)),
        function(g) {

            ids <- rownames(metadata)[
                metadata$group == g
            ]

            stopifnot(length(ids) == 2)

            data.frame(
                group = g,
                replicate_1 = ids[1],
                replicate_2 = ids[2],
                pearson = cor(
                    vst_matrix[, ids[1]],
                    vst_matrix[, ids[2]],
                    method = "pearson"
                ),
                spearman = cor(
                    vst_matrix[, ids[1]],
                    vst_matrix[, ids[2]],
                    method = "spearman"
                )
            )
        }
    )
)

cat("\nREPLICATE CONSISTENCY\n")
print(replicate_qc, row.names = FALSE)

write.csv(
    replicate_qc,
    "results/qc/rnaseq/replicate_correlations.csv",
    row.names = FALSE
)

writeLines(
    capture.output(sessionInfo()),
    "results/qc/rnaseq/R_session_info.txt"
)

cat("\nNormalisation and QC completed successfully!\n")
