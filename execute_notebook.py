"""Execute a Jupyter notebook's code cells in-process and embed stdout, tables, and PNG plots."""

import base64
import io
import os
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from nbformat.v4 import new_output


def execute_notebook(path: str) -> None:
    nb = nbformat.read(path, as_version=4)

    current_outputs = []
    exec_count = 0

    def custom_display(*objs):
        for obj in objs:
            data = {}
            if hasattr(obj, "to_html"):
                try:
                    data["text/html"] = obj.to_html(max_rows=50, max_cols=50)
                except Exception:
                    pass
            data["text/plain"] = repr(obj)
            current_outputs.append(new_output("display_data", data=data, metadata={}))

    def custom_show(*args, **kwargs):
        fig_nums = plt.get_fignums()
        for num in fig_nums:
            fig = plt.figure(num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
            buf.seek(0)
            img_b64 = base64.b64encode(buf.read()).decode("ascii")
            buf.close()
            current_outputs.append(
                new_output(
                    "display_data",
                    data={
                        "image/png": img_b64,
                        "text/plain": f"<Figure size {int(fig.get_figwidth()*fig.dpi)}x{int(fig.get_figheight()*fig.dpi)}>",
                    },
                    metadata={},
                )
            )
            plt.close(fig)

    plt.show = custom_show
    namespace = {"__name__": "__main__", "display": custom_display}

    # Ensure matplotlib respects our custom show even after pyplot re-imports
    import matplotlib.pyplot as _plt_mod
    _plt_mod.show = custom_show

    total_code = sum(1 for c in nb.cells if c.cell_type == "code")
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        exec_count += 1
        current_outputs = []
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        print(f"[Cell {exec_count}/{total_code}] Running...", flush=True)
        try:
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                compiled = compile(cell.source, f"<cell-{exec_count}>", "exec")
                exec(compiled, namespace)
        except Exception as exc:
            err_text = stdout_buf.getvalue()
            if err_text:
                current_outputs.append(new_output("stream", name="stdout", text=err_text))
            tb = traceback.format_exc()
            current_outputs.append(
                new_output(
                    "error",
                    ename=type(exc).__name__,
                    evalue=str(exc),
                    traceback=tb.splitlines(),
                )
            )
            cell.outputs = current_outputs
            cell.execution_count = exec_count
            nbformat.write(nb, path)
            raise RuntimeError(f"Error in code cell {exec_count}:\n{tb}") from exc

        out_text = stdout_buf.getvalue()
        if out_text:
            current_outputs.insert(0, new_output("stream", name="stdout", text=out_text))
        err_text = stderr_buf.getvalue()
        if err_text:
            current_outputs.append(new_output("stream", name="stderr", text=err_text))

        cell.outputs = current_outputs
        cell.execution_count = exec_count

    nbformat.validate(nb)
    nbformat.write(nb, path)
    print(f"Successfully executed and validated {path} ({exec_count} code cells).")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "Student_Performance_Prediction.ipynb"
    execute_notebook(target)
