suppressPackageStartupMessages({
    library(GenomicRanges)
    library(data.table)
    library(ggplot2)
})

raw_dir <- "data/raw/GSE207643"
out_dir <- "results/peaks/parclip"
fig_dir <- "figures/parclip"

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

groups <- list(
    HeLa_Control = c("GSM6304265", "GSM6304266"),
    HeLa_NSUN2_KD = c("GSM6304267", "GSM6304268"),
    K562_Control = c("GSM6304269", "GSM6304270"),
    K562_NSUN2_KD = c("GSM6304271", "GSM6304272"),
    K562_SRSF2_P95H = c("GSM6304273", "GSM6304274")
)

load_clusters <- function(sample_id) {

    files <- list.files(
        raw_dir,
        pattern = paste0("^", sample_id, ".*clusters.txt.gz$"),
        full.names = TRUE
    )

    stopifnot(length(files) == 1)

    con <- gzfile(files[1], "rt")
    df <- as.data.table(read.csv(con))
    close(con)

    required <- c(
        "Chromosome", "ClusterStart",
        "ClusterEnd", "Strand", "ReadCount"
    )

    stopifnot(all(required %in% names(df)))

    stopifnot(
        all(df$ClusterStart >= 1),
        all(df$ClusterEnd >= df$ClusterStart),
        all(df$Strand %in% c("+", "-"))
    )

    gr <- GRanges(
        seqnames = df$Chromosome,
        ranges = IRanges(
            start = df$ClusterStart,
            end = df$ClusterEnd
        ),
        strand = df$Strand
    )

    mcols(gr)$read_count <- df$ReadCount

    canonical <- paste0("chr", c(1:22, "X", "Y"))

    original_n <- length(gr)

    gr <- gr[
        as.character(seqnames(gr)) %in% canonical
    ]

    seqlevels(gr, pruning.mode = "coarse") <- canonical

    genome(gr) <- "hg19"

    cat(
        sample_id,
        "| Retained:", length(gr),
        "| Excluded:", original_n - length(gr),
        "| Retained percentage:",
        round(100 * length(gr) / original_n, 4),
        "\n"
    )

    return(gr)
}

summary_list <- list()
consensus_sets <- list()

for (group in names(groups)) {

    cat("\n", strrep("=", 65), "\n")
    cat("GROUP:", group, "\n")
    cat(strrep("=", 65), "\n")

    ids <- groups[[group]]

    r1 <- load_clusters(ids[1])
    r2 <- load_clusters(ids[2])

    hits <- findOverlaps(
        r1, r2,
        ignore.strand = FALSE,
        minoverlap = 1L
    )

    supported_r1 <- unique(queryHits(hits))
    supported_r2 <- unique(subjectHits(hits))

    # Intersect genomic coverage supported
    # by both biological replicates.

    consensus <- intersect(
        reduce(r1, ignore.strand = FALSE),
        reduce(r2, ignore.strand = FALSE),
        ignore.strand = FALSE
    )

    consensus <- sort(consensus)

    stopifnot(
        all(countOverlaps(
            consensus, r1,
            ignore.strand = FALSE
        ) > 0),
        all(countOverlaps(
            consensus, r2,
            ignore.strand = FALSE
        ) > 0)
    )

    consensus_sets[[group]] <- consensus

    df <- as.data.frame(consensus)

    df$binding_site_id <- paste0(
        group, "_", seq_len(nrow(df))
    )

    df$replicate_support <- 2L

    fwrite(
        df,
        file.path(out_dir, paste0(group, "_consensus.tsv")),
        sep = "\t"
    )

    # BED uses 0-based, half-open coordinates.
    bed <- data.table(
        chromosome = as.character(seqnames(consensus)),
        start = start(consensus) - 1L,
        end = end(consensus),
        name = df$binding_site_id,
        score = 0L,
        strand = as.character(strand(consensus))
    )

    fwrite(
        bed,
        file.path(out_dir, paste0(group, "_consensus.bed")),
        sep = "\t",
        col.names = FALSE
    )

    stats <- data.table(
        group = group,
        replicate_1_clusters = length(r1),
        replicate_2_clusters = length(r2),
        replicate_1_supported = length(supported_r1),
        replicate_2_supported = length(supported_r2),
        replicate_1_support_pct =
            100 * length(supported_r1) / length(r1),
        replicate_2_support_pct =
            100 * length(supported_r2) / length(r2),
        overlapping_pairs = length(hits),
        consensus_regions = length(consensus),
        median_consensus_width = median(width(consensus)),
        total_consensus_nt = sum(width(consensus))
    )

    summary_list[[group]] <- stats

    print(stats)
}

summary <- rbindlist(summary_list)

fwrite(
    summary,
    file.path(out_dir, "consensus_summary.csv")
)

saveRDS(
    consensus_sets,
    file.path(out_dir, "consensus_binding_sites.rds")
)

p1 <- ggplot(
    summary,
    aes(x = group, y = consensus_regions, fill = group)
) +
    geom_col(width = 0.7, show.legend = FALSE) +
    geom_text(
        aes(label = scales::comma(consensus_regions)),
        vjust = -0.5,
        size = 3.5
    ) +
    scale_y_continuous(
        labels = scales::comma,
        expand = expansion(mult = c(0, 0.15))
    ) +
    theme_bw(base_size = 12) +
    labs(
        title = "Replicate-supported SRSF2 binding regions",
        x = NULL,
        y = "Consensus binding regions"
    ) +
    theme(
        axis.text.x = element_text(angle = 35, hjust = 1)
    )

ggsave(
    file.path(fig_dir, "06_consensus_binding_regions.png"),
    p1, width = 10, height = 6, dpi = 300
)

support <- melt(
    summary,
    id.vars = "group",
    measure.vars = c(
        "replicate_1_support_pct",
        "replicate_2_support_pct"
    ),
    variable.name = "replicate",
    value.name = "support_pct"
)

p2 <- ggplot(
    support,
    aes(x = group, y = support_pct, fill = replicate)
) +
    geom_col(position = "dodge", width = 0.7) +
    scale_y_continuous(limits = c(0, 100)) +
    scale_fill_discrete(
        labels = c("Replicate 1", "Replicate 2")
    ) +
    theme_bw(base_size = 12) +
    labs(
        title = "PAR-CLIP replicate support",
        x = NULL,
        y = "Clusters overlapping other replicate (%)",
        fill = NULL
    ) +
    theme(
        axis.text.x = element_text(angle = 35, hjust = 1)
    )

ggsave(
    file.path(fig_dir, "07_replicate_support.png"),
    p2, width = 10, height = 6, dpi = 300
)

cat("\n", strrep("=", 65), "\n")
cat("CONSENSUS BINDING SITE SUMMARY\n")
cat(strrep("=", 65), "\n")

print(as.data.frame(summary), row.names = FALSE)

cat("\nTotal consensus regions:",
    sum(summary$consensus_regions), "\n")

cat("\nPAR-CLIP consensus analysis completed!\n")
