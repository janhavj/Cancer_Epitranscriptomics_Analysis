suppressPackageStartupMessages({
    library(DESeq2)
    library(ggplot2)
})

OUT <- "results/differential/rnaseq"
FIG <- "figures/rnaseq/differential"

dir.create(OUT, recursive = TRUE,
           showWarnings = FALSE)

dir.create(FIG, recursive = TRUE,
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
    identical(colnames(counts), rownames(metadata))
)

contrast_plan <- data.frame(
    id = c("C01", "C02", "C03", "C04"),
    cell_line = c("HeLa", "HeLa", "K562", "K562"),
    treatment = c(
        "NSUN2_KD",
        "SRSF2_KD",
        "NSUN2_KD",
        "SRSF2_P95H"
    )
)

summary_list <- list()
target_list <- list()

for (cell in c("HeLa", "K562")) {

    cat("\n", strrep("=", 70), "\n")
    cat("CELL LINE:", cell, "\n")
    cat(strrep("=", 70), "\n")

    meta <- metadata[
        metadata$cell_line == cell,
        , drop = FALSE
    ]

    mat <- counts[
        , rownames(meta),
        drop = FALSE
    ]

    meta$condition <- relevel(
        factor(meta$condition),
        ref = "Control"
    )

    keep <- rowSums(mat >= 10) >= 2
    mat <- mat[keep, , drop = FALSE]

    cat("Samples:", ncol(mat), "\n")
    cat("Retained genes:", nrow(mat), "\n")

    dds <- DESeqDataSetFromMatrix(
        countData = mat,
        colData = meta,
        design = ~ condition
    )

    dds <- DESeq(dds)

    saveRDS(
        dds,
        file.path(OUT, paste0(cell, "_dds.rds"))
    )

    # Cell-line-specific exploratory PCA

    vsd <- varianceStabilizingTransformation(
        dds,
        blind = FALSE
    )

    pca <- plotPCA(
        vsd,
        intgroup = "condition",
        returnData = TRUE
    )

    pv <- round(
        100 * attr(pca, "percentVar"), 2
    )

    p <- ggplot(
        pca,
        aes(PC1, PC2, colour = condition)
    ) +
        geom_point(size = 4) +
        geom_text(
            aes(label = name),
            vjust = -1,
            size = 3
        ) +
        theme_bw(base_size = 12) +
        labs(
            title = paste(cell, "RNA-seq PCA"),
            x = paste0("PC1: ", pv[1], "%"),
            y = paste0("PC2: ", pv[2], "%")
        )

    ggsave(
        file.path(FIG, paste0(cell, "_PCA.png")),
        p, width = 8, height = 6, dpi = 300
    )

    plan <- contrast_plan[
        contrast_plan$cell_line == cell,
    ]

    for (i in seq_len(nrow(plan))) {

        id <- plan$id[i]
        treatment <- plan$treatment[i]

        name <- paste(
            id, cell, treatment, "vs_Control",
            sep = "_"
        )

        res <- results(
            dds,
            contrast = c(
                "condition",
                treatment,
                "Control"
            ),
            alpha = 0.05
        )

        df <- as.data.frame(res)
        df$gene <- rownames(df)

        df <- df[, c(
            "gene",
            "baseMean",
            "log2FoldChange",
            "lfcSE",
            "stat",
            "pvalue",
            "padj"
        )]

        df$status <- "Not_significant"

        df$status[is.na(df$padj)] <- "Not_testable"

        df$status[
            !is.na(df$padj) &
            df$padj < 0.05 &
            df$log2FoldChange >= 1
        ] <- "Upregulated"

        df$status[
            !is.na(df$padj) &
            df$padj < 0.05 &
            df$log2FoldChange <= -1
        ] <- "Downregulated"

        df <- df[order(df$padj), ]

        write.csv(
            df,
            file.path(OUT, paste0(name, "_all.csv")),
            row.names = FALSE
        )

        deg <- df[
            df$status %in% c(
                "Upregulated",
                "Downregulated"
            ),
        ]

        write.csv(
            deg,
            file.path(OUT, paste0(name, "_DEGs.csv")),
            row.names = FALSE
        )

        summary_list[[id]] <- data.frame(
            contrast = id,
            cell_line = cell,
            treatment = treatment,
            retained_genes = nrow(df),
            tested_genes = sum(!is.na(df$pvalue)),
            adjusted_p_available = sum(!is.na(df$padj)),
            significant_FDR = sum(
                df$padj < 0.05,
                na.rm = TRUE
            ),
            upregulated = sum(
                df$status == "Upregulated"
            ),
            downregulated = sum(
                df$status == "Downregulated"
            ),
            total_DEGs = nrow(deg)
        )

        # Inspect experimental target genes

        target_map <- c(
            "ENSG00000037474" = "NSUN2",
            "ENSG00000161547" = "SRSF2"
        )

        targets <- df[
            df$gene %in% names(target_map),
            , drop = FALSE
        ]

        targets$gene_symbol <- unname(
            target_map[targets$gene]
        )

        stopifnot(nrow(targets) == 2)

        targets$contrast <- rep(id, nrow(targets))
        targets$cell_line <- rep(cell, nrow(targets))
        targets$treatment <- rep(treatment, nrow(targets))

        if (nrow(targets) == 0) {
            warning(
                paste("No exact target gene matches in", id)
            )
        }

        target_list[[id]] <- targets

        # Volcano plot

        plot_df <- df[!is.na(df$padj), ]

        plot_df$neglog10padj <- -log10(
            pmax(plot_df$padj, 1e-300)
        )

        volcano <- ggplot(
            plot_df,
            aes(
                log2FoldChange,
                neglog10padj,
                colour = status
            )
        ) +
            geom_point(
                alpha = 0.5,
                size = 1
            ) +
            geom_vline(
                xintercept = c(-1, 1),
                linetype = "dashed"
            ) +
            geom_hline(
                yintercept = -log10(0.05),
                linetype = "dashed"
            ) +
            scale_colour_manual(values = c(
                "Upregulated" = "#D73027",
                "Downregulated" = "#4575B4",
                "Not_significant" = "grey70"
            )) +
            theme_bw(base_size = 12) +
            labs(
                title = paste(cell, treatment, "vs Control"),
                subtitle = paste(
                    "Large-effect DEGs:", nrow(deg)
                ),
                x = "Log2 fold change",
                y = "-Log10 adjusted p-value",
                colour = "Classification"
            )

        ggsave(
            file.path(FIG, paste0(name, "_volcano.png")),
            volcano,
            width = 9,
            height = 7,
            dpi = 300
        )

        png(
            file.path(FIG, paste0(name, "_MA.png")),
            width = 2400,
            height = 1800,
            res = 300
        )

        plotMA(
            res,
            alpha = 0.05,
            main = paste(cell, treatment, "vs Control")
        )

        dev.off()

        cat("\nCONTRAST:", name, "\n")
        print(summary_list[[id]], row.names = FALSE)

        cat("\nTOP 10 DIFFERENTIALLY EXPRESSED GENES\n")
        print(head(deg, 10), row.names = FALSE)
    }
}

summary_df <- do.call(rbind, summary_list)
targets_df <- do.call(rbind, target_list)

write.csv(
    summary_df,
    file.path(OUT, "contrast_summary.csv"),
    row.names = FALSE
)

write.csv(
    targets_df,
    file.path(OUT, "target_gene_validation.csv"),
    row.names = FALSE
)

cat("\n", strrep("=", 70), "\n")
cat("DIFFERENTIAL EXPRESSION SUMMARY\n")
cat(strrep("=", 70), "\n")

print(summary_df, row.names = FALSE)

cat("\nEXPERIMENTAL TARGET GENE VALIDATION\n")

print(
    targets_df[, c(
        "contrast",
        "gene",
        "gene_symbol",
        "baseMean",
        "log2FoldChange",
        "pvalue",
        "padj"
    )],
    row.names = FALSE
)

cat("\nDifferential expression analysis completed!\n")
