@rem Not -m gpuq, which looks in the current folder first: called from inside a worktree, it would run that worktree's code against the live queue.
@"%~dp0..\.venv\Scripts\python.exe" -c "import sys; sys.path.remove(''); from gpuq.gpu_run import main; sys.exit(main())" %*
