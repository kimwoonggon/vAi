/*=============================================================================
  Written by   (contributor)
  Test         ChildProcesses: a helper process's pid is counted while it runs
               and forgotten after (SAM 3D's programs in the resource monitor).
=============================================================================*/

package ai.vai.app

import ai.vai.app.monitor.ChildProcesses
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ChildProcessesTest {
    @Test
    fun aHelperIsCountedWhileItRuns() {
        val p = ProcessBuilder("sleep", "5").start()
        try {
            val pid = ChildProcesses.track(p)
            assertEquals(p.pid(), pid)
            assertTrue(pid in ChildProcesses.pids)
            ChildProcesses.forget(pid)
            assertTrue(pid !in ChildProcesses.pids)
        } finally {
            p.destroy()
        }
    }
}
