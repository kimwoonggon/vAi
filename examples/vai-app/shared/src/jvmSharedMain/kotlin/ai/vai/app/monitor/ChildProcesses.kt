/*=============================================================================
  Written by   (contributor)
  Monitor      The app's own helper processes (SAM 3D's vAi programs): their
               CPU time, resident memory and GPU memory count as the app's in
               the resource monitor, since the work is the app's.
=============================================================================*/

package ai.vai.app.monitor

import java.util.concurrent.ConcurrentHashMap

object ChildProcesses
{
    private val live = ConcurrentHashMap.newKeySet<Long>()

    val pids: Set<Long> get() = live

    /** Counts [p] until [forget]; its pid, or -1 where the platform does not give it. */
    fun track(p: Process): Long
    {
        val pid = pidOf(p)
        if (pid > 0) live.add(pid)
        return pid
    }

    fun forget(pid: Long) { live.remove(pid) }

    // Process.pid() (Java 9; not on every Android), else the field Android's and older JDKs' process has.
    private fun pidOf(p: Process): Long =
        runCatching { p.pid() }.getOrNull()
            ?: runCatching { p.javaClass.getDeclaredField("pid").apply { isAccessible = true }.getInt(p).toLong() }.getOrNull()
            ?: -1L
}
