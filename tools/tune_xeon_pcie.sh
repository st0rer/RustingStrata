#!/usr/bin/env bash
# Optional Linux host tuning helper for Xeon Haswell-EP + PCIe Gen2 x16 (CMP 50HX) + large RAM.
# Default mode is read-only audit; pass `--apply` (with sudo/root) for live sysctl/THP/cpupower tweaks.
set -euo pipefail

APPLY=0
if [[ "${1:-}" == "--apply" ]]; then
    APPLY=1
fi

echo "=== RustingStrata Xeon + CMP 50HX PCIe/OS Check ==="

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "--- GPU PCIe Link ---"
    nvidia-smi --query-gpu=name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv,noheader || true
fi

if [[ -f /proc/driver/nvidia/params ]]; then
    echo "--- NVIDIA Driver PCIe Params ---"
    grep -E "EnablePCIERelaxedOrderingMode|PreserveVideoMemoryAllocations" /proc/driver/nvidia/params || true
fi

echo "--- Kernel Cmdline & Live Tunables ---"
cat /proc/cmdline
echo "vm.swappiness=$(sysctl -n vm.swappiness 2>/dev/null || echo unknown)"
echo "kernel.sched_autogroup_enabled=$(sysctl -n kernel.sched_autogroup_enabled 2>/dev/null || echo unknown)"
if [[ -r /sys/kernel/mm/transparent_hugepage/enabled ]]; then
    echo "thp.enabled=$(cat /sys/kernel/mm/transparent_hugepage/enabled)"
    echo "thp.defrag=$(cat /sys/kernel/mm/transparent_hugepage/defrag)"
fi

if [[ "$APPLY" -eq 1 ]]; then
    if [[ "${EUID}" -ne 0 ]]; then
        echo "Error: --apply requires root (run with sudo)." >&2
        exit 1
    fi
    BACKUP="/var/tmp/rustingstrata-tune-backup-$(date +%Y%m%d-%H%M%S).txt"
    {
        echo "vm.swappiness=$(sysctl -n vm.swappiness 2>/dev/null || echo unknown)"
        echo "kernel.sched_autogroup_enabled=$(sysctl -n kernel.sched_autogroup_enabled 2>/dev/null || echo unknown)"
        [[ -r /sys/kernel/mm/transparent_hugepage/enabled ]] && echo "thp.enabled=$(cat /sys/kernel/mm/transparent_hugepage/enabled)"
        [[ -r /sys/kernel/mm/transparent_hugepage/defrag ]] && echo "thp.defrag=$(cat /sys/kernel/mm/transparent_hugepage/defrag)"
    } > "$BACKUP"
    echo "Saved previous values to $BACKUP"

    echo "--- Applying Live Runtime Tunables ---"
    # ZRAM on CachyOS/DietPi relies on swappiness > 1 to swap cold anonymous pages into compressed RAM; leaving it
    # at 1 can hurt large-model runs that overflow RAM. FORCE_SWAPPINESS=1 overrides.
    if swapon --show=NAME,TYPE --noheadings 2>/dev/null | grep -qi zram; then
        if [[ "${FORCE_SWAPPINESS:-0}" == "1" ]]; then
            sysctl -w vm.swappiness=1 || true
        else
            echo "zram is active: leaving vm.swappiness=$(sysctl -n vm.swappiness) (FORCE_SWAPPINESS=1 to override)"
        fi
    else
        sysctl -w vm.swappiness=1 || true
    fi
    sysctl -w kernel.sched_autogroup_enabled=0 || true
    if [[ -w /sys/kernel/mm/transparent_hugepage/enabled ]]; then
        echo madvise > /sys/kernel/mm/transparent_hugepage/enabled || echo "warn: could not set THP enabled"
    fi
    if [[ -w /sys/kernel/mm/transparent_hugepage/defrag ]]; then
        (echo defer+madvise > /sys/kernel/mm/transparent_hugepage/defrag) || (echo madvise > /sys/kernel/mm/transparent_hugepage/defrag) || echo "warn: could not set THP defrag"
    fi
    if command -v cpupower >/dev/null 2>&1; then
        cpupower frequency-set -g performance || true
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi -pm 1 || true
    fi
    echo "--- Readback (verify) ---"
    echo "vm.swappiness=$(sysctl -n vm.swappiness 2>/dev/null || echo unknown)"
    echo "kernel.sched_autogroup_enabled=$(sysctl -n kernel.sched_autogroup_enabled 2>/dev/null || echo unknown)"
    [[ -r /sys/kernel/mm/transparent_hugepage/enabled ]] && echo "thp.enabled=$(cat /sys/kernel/mm/transparent_hugepage/enabled)"
    [[ -r /sys/kernel/mm/transparent_hugepage/defrag ]] && echo "thp.defrag=$(cat /sys/kernel/mm/transparent_hugepage/defrag)"
    echo "Note: these live changes are not persistent; kernel cmdline (below) needs a manual edit and reboot."
else
    cat <<'EOF'

--- Recommended Persistent Config (apply manually if not already present) ---
1) /etc/modprobe.d/nvidia-strata.conf (reduces PCIe Gen2 x16 transaction stalls on Xeon root complex):
   options nvidia NVreg_EnablePCIERelaxedOrderingMode=1

2) Kernel cmdline (GRUB / systemd-boot) for minimal C-state & PCIe wake-up latency:
   iommu=pt pcie_aspm=off pci=pcie_bus_perf intel_idle.max_cstate=1

3) Live sysctl/THP tweaks (or run: sudo bash tools/tune_xeon_pcie.sh --apply):
   vm.swappiness=1
   kernel.sched_autogroup_enabled=0
   /sys/kernel/mm/transparent_hugepage/enabled -> madvise
   /sys/kernel/mm/transparent_hugepage/defrag  -> defer+madvise
EOF
fi
