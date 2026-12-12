/*=============================================================================
  Written by   (contributor)
  Android      Keeps the app in the foreground while a long job runs (SAM 3D
               takes minutes on a phone): without it, leaving the app lets
               Android stop the process and the job dies with it. The job
               itself stays where it is (the app's coroutine and subprocess);
               this service only holds a notification and the process's
               priority, from the job's start to its end.
=============================================================================*/

package ai.vai.app.android

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder

class JobService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CHANNEL, "Jobs", NotificationManager.IMPORTANCE_LOW))
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE)
        val n = Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_launcher)
            .setContentTitle(intent?.getStringExtra(EXTRA_TITLE) ?: "vAi")
            .setContentText(intent?.getStringExtra(EXTRA_TEXT) ?: "")
            .setContentIntent(open)
            .setOngoing(true)
            .build()
        startForeground(ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        return START_NOT_STICKY
    }

    companion object {
        private const val CHANNEL = "jobs"
        private const val ID = 7
        private const val EXTRA_TITLE = "title"
        private const val EXTRA_TEXT = "text"

        fun start(context: Context, title: String, text: String) {
            context.startForegroundService(Intent(context, JobService::class.java)
                .putExtra(EXTRA_TITLE, title).putExtra(EXTRA_TEXT, text))
        }

        fun stop(context: Context) { context.stopService(Intent(context, JobService::class.java)) }
    }
}
